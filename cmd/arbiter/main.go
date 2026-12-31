package main

import (
	"context"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"time"
)

// reapOrphanWorkers kills any worker subprocesses left over from a previous
// arbiter lifetime. When the Go server is killed (crash, SIGKILL, auto-restart
// timeout), its worker children are reparented to init and keep holding VRAM
// and ports. Next arbiter startup can't evict them because it doesn't own them,
// and can't reserve VRAM because they're consuming it — so every subsequent
// load fails with "VRAM reserve failed", the circuit breaker trips after 3
// tries, and every queued job is parked indefinitely.
//
// The reaper finds llama-server, vllm-chat-worker, llm-worker and
// arbiter.worker_main processes and SIGKILLs only true orphans (see
// reapOwnedOrphans): a worker whose process tree has been reparented to init,
// or that sits in this arbiter's own cgroup. A worker still owned by another
// live process tree in another cgroup, such as a separately managed Arbiter
// lane in its own systemd unit, is left to its owner.
func reapOrphanWorkers() {
	reaped := reapOwnedOrphans(startupReapPatterns, os.Getpid(), 0)
	for _, pid := range reaped {
		slog.Warn("reaped orphan worker from prior arbiter", "pid", pid)
	}
	if len(reaped) > 0 {
		time.Sleep(2 * time.Second) // let VRAM actually release before the scheduler starts
	}
}

func main() {
	// Protect this process from the OOM killer — worker subprocesses are set to
	// OomScoreAdj=500 (in proc.go) so the kernel will kill them first.
	if err := os.WriteFile("/proc/self/oom_score_adj", []byte("-200"), 0o644); err != nil {
		// Non-fatal: may not have permission in all environments
		slog.Warn("could not set oom_score_adj", "error", err)
	}

	// Structured logging to stderr. Level is overridable via ARBITER_LOG_LEVEL
	// (debug|info|warn|error) so we can flip to debug at runtime without rebuilding.
	logLevel := slog.LevelInfo
	switch strings.ToLower(strings.TrimSpace(os.Getenv("ARBITER_LOG_LEVEL"))) {
	case "debug":
		logLevel = slog.LevelDebug
	case "warn", "warning":
		logLevel = slog.LevelWarn
	case "error":
		logLevel = slog.LevelError
	}
	slog.SetDefault(slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: logLevel})))

	// Kill any leftover worker subprocesses from a prior arbiter lifetime.
	// If this arbiter was hard-killed, its workers survive as init-children
	// and keep holding VRAM, which makes every subsequent model load fail.

	// Find project root (directory containing go.mod)
	projectRoot, _ := filepath.Abs(".")
	if _, err := os.Stat(filepath.Join(projectRoot, "go.mod")); os.IsNotExist(err) {
		exe, _ := os.Executable()
		projectRoot = filepath.Dir(exe)
	}

	// Load config
	cfg, err := LoadConfig(projectRoot)
	if err != nil {
		slog.Error("failed to load config", "error", err)
		os.Exit(1)
	}

	// Output dirs — jobs/logs/refs go to ARBITER_OUTPUT_DIR if set (e.g. network share),
	// DB stays local (SQLite over network is unsafe).
	outputDir := filepath.Join(projectRoot, "output")
	if cfg.OutputDir != "" {
		outputDir = cfg.OutputDir
	}
	for _, subdir := range []string{"jobs", "logs", "refs", "gpu-idle-kills"} {
		if err := os.MkdirAll(filepath.Join(outputDir, subdir), 0o755); err != nil {
			slog.Error("create output directory", "subdir", subdir, "error", err)
			os.Exit(1)
		}
	}

	// Event logger
	eventLog := NewEventLogger(filepath.Join(outputDir, "logs"))
	defer eventLog.Close()

	// Store — DB always on local disk regardless of ARBITER_OUTPUT_DIR
	dbPath := filepath.Join(projectRoot, "output", "arbiter.db")
	store, err := NewStore(dbPath)
	if err != nil {
		slog.Error("failed to open store", "error", err)
		os.Exit(1)
	}
	defer store.Close()

	recovered, _ := store.RecoverFromCrash()
	if recovered > 0 {
		slog.Info("recovered jobs from crash", "count", recovered)
	}

	// Python path
	pythonBin := filepath.Join(projectRoot, ".venv", "bin", "python")
	if _, err := os.Stat(pythonBin); os.IsNotExist(err) {
		pythonBin = "python3"
	}

	// Instance manager
	mgr := NewInstanceManager(cfg, pythonBin, projectRoot)
	// Recover the exact durable managed generation before any local GPU
	// reservation or generic orphan processing. Other hosts/remote jobs
	// remain available even when the prior local owner is unresolved.
	if runtime.GOOS == "linux" {
		boot, err := qwenBootID()
		var ledger *qwenGenerationLedger
		if err == nil {
			ledger, err = openQwenGenerationLedger(projectRoot, boot)
		}
		if err != nil {
			mgr.qwenRecoveryHeldGB = max(90, cfg.VRAMBudgetGB)
			slog.Error("Qwen durable owner unavailable; GPU reservation held", "error", err)
		} else {
			mgr.qwenLedger = ledger
			defer ledger.Close()
			mgr.qwenRecoveryHeldGB = ledger.recoverPrior()
			if mgr.qwenRecoveryHeldGB > 0 {
				slog.Warn("prior Qwen generation remains accounted", "gb", mgr.qwenRecoveryHeldGB)
			}
		}
		mgr.usedGB = mgr.qwenRecoveryHeldGB
	}
	reapOrphanWorkers()

	setupInstances(cfg, mgr, pythonBin, projectRoot)

	// Register job type mappings for LLM models (restored from config)
	for modelID := range cfg.Models {
		if strings.HasPrefix(modelID, "llm:") {
			name := strings.TrimPrefix(modelID, "llm:")
			JobTypeToModel["chat-completion:"+name] = modelID
			slog.Info("registered LLM job type", "type", "chat-completion:"+name, "model", modelID)
		}
	}

	// Dedup cache
	store.InitDedup()

	// Re-populate dedup cache from queued jobs and remove duplicates
	deduped := store.DedupRecoveredJobs()
	if deduped > 0 {
		slog.Info("deduped recovered jobs", "removed", deduped)
	}
	reconciledFollowers := store.ReconcileFollowingJobs(outputDir)
	if reconciledFollowers > 0 {
		slog.Info("reconciled follower jobs", "count", reconciledFollowers)
	}

	// Scheduler
	sched := NewScheduler(cfg, store, mgr, eventLog, outputDir)

	// Remove inbox files that belong to no active job (runs in background so
	// it doesn't delay server startup — can be thousands of files after crashes).
	go func() {
		if n, err := sched.CleanupOrphanedInboxFiles(); err != nil {
			slog.Warn("inbox orphan cleanup failed", "error", err)
		} else if n > 0 {
			slog.Info("inbox orphan cleanup: removed files", "count", n)
		}
	}()

	// API
	api := NewAPI(cfg, store, mgr, sched, eventLog, outputDir, projectRoot)

	// Wire the content-addressed chat cache (owned by the API) into the
	// scheduler so async chat-completion jobs populate the same cache the sync
	// path reads, and start the daily sweeper (with an immediate startup sweep).
	sched.SetLLMCache(api.llmCache)

	// Per-host liveness monitor (Phase 3): polls every remote host's
	// /api/version, flips it absent on consecutive failures (firing the active-
	// cancel hook so failover is fast), and exposes the reachability predicate
	// PickInstanceForJob uses to skip dead hosts. No remote hosts → no-op.
	hostMonitor := NewHostMonitor(cfg, mgr, eventLog, sched)
	mgr.SetReachabilityFunc(hostMonitor.IsReachable)
	api.SetHostMonitor(hostMonitor)

	// Context for graceful shutdown
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	// Start background goroutines
	go sched.Run(ctx)
	go hostMonitor.Run(ctx)
	go sched.RunScheduledWatchdog(ctx)
	go sched.RunInFlightReconciler(ctx)
	go sched.RunKeepalive(ctx)
	go sched.RunJobWatchdog(ctx)
	go sched.RunModelHealthWatchdog(ctx)
	go sched.RunVRAMWatchdog(ctx)
	go sched.RunInboxWatchdog(ctx)
	go NewMemoryWatchdog(cfg, mgr, eventLog, projectRoot).Run(ctx, 30*time.Second)
	go NewEmergencyGuardian(cfg, mgr, eventLog).Run(ctx, 0)
	go NewGPUIdleWatchdog(cfg, mgr, store, eventLog, outputDir).Run(ctx)
	// LLM chat cache sweeper: immediate startup sweep + daily thereafter.
	api.StartLLMCacheSweeper(ctx.Done())
	if cfg.ShareMount != "" {
		// Probe the mount root itself — contains inbox/ and output/ subdirs,
		// so ReadDir always gets a real server round-trip.
		go RunShareWatchdog(ctx, cfg.ShareMount, cfg.ShareMount, eventLog)
	}

	// Dedup cache cleanup (hourly)
	go func() {
		ticker := time.NewTicker(time.Hour)
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				n := store.DedupCleanup(86400)
				if n > 0 {
					slog.Info("dedup cache cleanup", "removed", n)
				}
			}
		}
	}()

	// Terminal job prune (one small batch per minute, plus one pass at startup):
	// drop completed/
	// failed/cancelled rows older than 10 days so /v1/ps stats scans stay fast
	// and arbiter.db cannot grow without bound.
	go RunJobPruner(ctx.Done(), store, outputDir, time.Minute)

	done := make(chan struct{})
	go func() {
		<-ctx.Done()
		close(done)
	}()
	go api.RunPSCache(done)

	// Start HTTP server
	addr := fmt.Sprintf("%s:%d", cfg.Host, cfg.Port)
	srv := &http.Server{
		Addr:    addr,
		Handler: api.Handler(),
	}

	eventLog.Log("server.start", map[string]any{
		"vram_budget_gb":       cfg.VRAMBudgetGB,
		"recovered_jobs":       recovered,
		"reconciled_followers": reconciledFollowers,
	})
	slog.Info("arbiter started", "addr", addr, "vram_budget_gb", cfg.VRAMBudgetGB)

	// Graceful shutdown trigger shared by the signal handler and the drain
	// monitor (POST /v1/drain {"shutdown_when_idle":true}).
	gracefulShutdown := func() {
		slog.Info("shutting down...")
		sched.MarkShuttingDown()
		cancel()
		if err := srv.Shutdown(context.Background()); err != nil {
			slog.Error("graceful HTTP shutdown failed", "error", err)
		}
	}
	api.SetShutdownFunc(gracefulShutdown)

	// Handle shutdown signals
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)

	go func() {
		<-sigCh
		gracefulShutdown()
	}()

	if err := srv.ListenAndServe(); err != http.ErrServerClosed {
		slog.Error("server error", "error", err)
	}

	// Cleanup
	mgr.KillAll()
	// Catch any grandchildren that got reparented to init when their direct
	// worker parent died — same pattern as startup reaper. Without this pass,
	// a shutdown leaves llama-server / vllm processes holding VRAM forever.
	reapOrphanWorkers()
	eventLog.Log("server.stop", map[string]any{
		"uptime_seconds": time.Since(api.startTime).Seconds(),
	})
	slog.Info("arbiter stopped")
}

// setupInstances creates Instance objects for all configured models.
func setupInstances(cfg *Config, mgr *InstanceManager, pythonBin, projectRoot string) {
	for modelID, modelCfg := range cfg.Models {
		policyErr := validateModelWorkerPolicy(projectRoot, modelID, modelCfg, cfg.HasLocalPlacement(modelCfg))
		if policyErr != nil {
			slog.Error("security policy: refused to register model",
				"model", modelID, "policy", policyErr)
			continue
		}
		mgr.EnsureModel(modelID)
		placements := modelCfg.PlacementsOrDefault()

		// One Instance per placement host. The LOCAL host (spark) gets the full
		// local-subprocess pool (max_instances replicas) — identical to today.
		// Each REMOTE host gets a single RemoteHTTPBackend instance: ollama
		// serializes per model so there's no value in local replicas of a remote
		// placement; MaxConcurrent still governs how many jobs queue against it.
		for _, host := range placements {
			if cfg.HostIsLocal(host) {
				n := *modelCfg.MaxInstances
				for i := 0; i < n; i++ {
					instanceID := modelID
					if n > 1 {
						instanceID = fmt.Sprintf("%s#%d", modelID, i)
					}
					inst := NewInstance(
						modelID, instanceID,
						modelCfg.MaxConcurrent,
						modelCfg.MemoryGB,
						pythonBin, projectRoot,
					)
					inst.host = LocalHost
					if len(modelCfg.WorkerCmd) > 0 {
						inst.workerCmd = cloneStrings(modelCfg.WorkerCmd)
					}
					inst.adapterParams = cloneAdapterParams(modelCfg.AdapterParams)
					mgr.Register(inst)
				}
				if n > 1 {
					slog.Info("registered multi-instance model",
						"model", modelID, "instances", n, "memory_each_gb", modelCfg.MemoryGB)
				}
				continue
			}

			// Remote placement: requires a host entry with an addr.
			hc, ok := cfg.Hosts[host]
			if !ok || hc.Addr == "" {
				slog.Warn("skipping remote placement with no host addr",
					"model", modelID, "host", host)
				continue
			}
			modelTag := remoteModelTag(modelCfg, modelID)
			inst := NewRemoteInstanceWithKind(
				modelID, fmt.Sprintf("%s@%s", modelID, host),
				host, hc.Addr, hc.OllamaAddr, modelTag, hc.KindOrDefault(),
				modelCfg.MaxConcurrent, modelCfg.MemoryGB, hc.ApiKey,
			)
			mgr.Register(inst)
			slog.Info("registered remote model placement",
				"model", modelID, "host", host, "addr", hc.Addr,
				"kind", hc.KindOrDefault(), "ollama_addr", hc.OllamaAddr, "tag", modelTag)
		}
	}
}

// remoteModelTag resolves the ollama model tag to call on a remote host. The
// model's "remote_model_tag" adapter param overrides; otherwise the arbiter
// model id is used as-is.
func remoteModelTag(mc ModelConfig, modelID string) string {
	if mc.AdapterParams != nil {
		if tag := mc.AdapterParams["remote_model_tag"]; tag != "" {
			return tag
		}
	}
	return modelID
}
