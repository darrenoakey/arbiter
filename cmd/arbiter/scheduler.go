package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type Scheduler struct {
	config    *Config
	store     *Store
	mgr       *InstanceManager
	logger    *EventLogger
	outputDir string
	inboxDir  string // if set, orphaned input files are swept after the multi-stage grace period
	// llmCache, when set, receives successful chat-completion results so the
	// async /v1/jobs chat path populates the same content-addressed cache the
	// sync /v1/chat/completions path uses. nil disables cache writes.
	llmCache     *LLMCache
	wake         chan struct{}
	shuttingDown atomic.Bool
	// draining: when set, the scheduler stops starting NEW jobs (queued jobs
	// stay queued, in-flight jobs run to completion). Used for graceful
	// shutdown / safe redeploy so a bounce never kills a running job.
	draining atomic.Bool
	// drainLeaseUntil: unix-nanos deadline for an externally requested drain.
	// A deploy that asks for drain must keep renewing its lease; if the
	// deploying process dies (crash, SIGKILL, gate deadline) the lease lapses
	// and the scheduler resumes dispatch on its own. Zero means "no lease" —
	// an indefinite drain, used by in-process graceful shutdown.
	drainLeaseUntil atomic.Int64
	cooldownMu      sync.Mutex
	cooldownUntil   map[string]time.Time // model -> skip until this time (load failures)
	pressureMu      sync.Mutex
	currentPressure float64 // sum of in-flight job pressure indices
	// Inference failure circuit-breaker
	failureCountMu       sync.Mutex
	failureCount         map[string]int       // model -> consecutive inference failures
	failurePaused        map[string]time.Time // model -> paused until (inference circuit-breaker)
	failureCooldownLevel map[string]int       // model -> escalation level (0=30s,1=1m,2=5m,3+=15m)
	// Load failure circuit-breaker
	loadFailureCountMu       sync.Mutex
	loadFailureCount         map[string]int       // model -> consecutive load failures
	loadFailurePaused        map[string]time.Time // model -> paused until
	loadFailureCooldownLevel map[string]int       // model -> escalation level
	// Per-job load-failure attempts — bounds the retry loop when a fresh worker
	// dies during load because the previous inference poisoned the CUDA state.
	// Without this, a single bad input could loop forever: subprocess dies
	// during load → requeue → subprocess dies during load → ... and every job
	// behind it is starved. Map is reset on successful load or terminal state.
	loadAttemptsMu sync.Mutex
	loadAttempts   map[string]int
	// Stream handoff: when a chat-completion-stream job is dispatched the
	// scheduler hands the picked instance to the API handler via instCh,
	// then blocks on doneCh until the handler finishes proxying SSE. The
	// slot remains reserved (via the same activeJobs accounting as any
	// other job) for the entire stream duration.
	streamMu       sync.Mutex
	streamHandoffs map[string]*streamHandoff
	// Rate-limit for the "scheduler ticked but dispatched nothing while queue
	// is non-empty" diagnostic log. Without rate-limiting we'd emit it every
	// 100ms tick and drown the log; without the log itself we have no way to
	// see why a queue with thousands of jobs isn't draining.
	lastIdleLogMu sync.Mutex
	lastIdleLog   time.Time
	// Auto-wake guard for parked models. A model scaled to max_instances=0
	// still accepts submissions, so if whoever parked it (typically to free
	// VRAM for a one-off big job) never restores it, its queue grows forever
	// and the model is silently dead — across restarts, because the 0 is
	// persisted (gemma4 outage, 2026-06-09: 186 queued jobs, dead overnight).
	// starvedSince records when backlog was first seen for a parked model;
	// once it has aged past the grace period the model is scaled back to 1.
	autoWakeMu        sync.Mutex
	starvedSince      map[string]time.Time
	lastAutoWakeCheck time.Time
	// inFlight is the authoritative registry of jobs currently owned by a live
	// dispatch goroutine. It is the single source of truth for the activeJobs
	// slot + pressure reservation each dispatch holds. Two problems this fixes:
	//   1. Double-dispatch: the scheduled-watchdog used to requeue a job whose
	//      dispatch was still loading its model (denoise loads take minutes,
	//      the watchdog fires at 15s), so the same job got picked and dispatched
	//      repeatedly. Each duplicate registered the same req_id and stranded
	//      the earlier goroutine, which never ran its defer → leaked activeJobs
	//      and pressure forever (instance pinned loaded, real jobs blocked).
	//   2. Divergence: /v1/ps (in-memory activeJobs + currentPressure) could
	//      silently drift from /v1/jobs (the store) with no reconciler. The
	//      registry lets RunInFlightReconciler detect a stranded entry (store
	//      says terminal but we still hold the reservation) and heal it.
	inFlightMu sync.Mutex
	inFlight   map[string]inFlightJob
	// failoverAttempts counts how many times a job has been transparently failed
	// over off a remote host (running→queued + excluded_hosts). Bounded by
	// maxFailoverAttempts so a pathological flapping fleet can't loop a job
	// forever; once exceeded the job fails terminal. Reset on terminal state.
	failoverMu       sync.Mutex
	failoverAttempts map[string]int
	// Relaxed-placement backstop (Fix 3): when honouring every excluded_hosts
	// leaves no reachable host, stale exclusions are relaxed so a job is never
	// permanently unplaceable. Relaxed dispatches are tagged on the in-flight
	// entry (inFlightJob.relaxed) so their failures route to relaxedFailures —
	// a SEPARATE bounded budget that can NEVER push a waiting job into terminal
	// failure (unlike failoverAttempts). On exhausting the bound the relaxed
	// pass disarms for relaxedExclusionCooldown, then re-arms.
	relaxedMu       sync.Mutex
	relaxedFailures map[string]int
	relaxedDisarmed map[string]time.Time
	// placementBackoff (Fix 4) suppresses re-scanning a job that just failed to
	// place for placementScanBackoff, so the bounded FIFO scan doesn't retry it
	// every 100ms tick.
	placementBackoffMu sync.Mutex
	placementBackoff   map[string]time.Time
}

type inFlightJob struct {
	inst     *Instance
	pressure float64
	// relaxed is true when this dispatch placed via the stale-exclusion backstop
	// (Fix 3). Its failures route to relaxedFailures, not failoverAttempts.
	relaxed bool
}

type streamHandoff struct {
	instCh   chan *Instance
	doneCh   chan error
	ctx      context.Context
	cancel   context.CancelFunc
	terminal chan nativeStreamTerminal
}

const maxLoadAttempts = 3

// maxFailoverAttempts bounds transparent mid-job failover so a flapping fleet
// can't loop a job forever. It is sized to the worst realistic chain length plus
// slack: walking every placement once, with a little headroom for a host that
// flaps back. Beyond it the job fails terminal. The progress guarantee still
// holds because spark (always reachable) is the final link, so a healthy fleet
// never approaches this cap.
const maxFailoverAttempts = 8

// staleExclusionMinAge is the minimum age an excluded_hosts entry must reach
// before it is forgiven — by ClearExcludedHostForActiveJobs (host RECOVERED /
// first successful probe) and by the relaxed-placement backstop. A just-written
// exclusion from an active flap is honoured; an older one records only a PAST
// absence and must not strand a job permanently. max(30s, 2× the 4s liveness
// interval) = 30s.
const staleExclusionMinAge = 30 * time.Second

// Relaxed-placement backstop (Fix 3): when honouring every exclusion leaves no
// reachable host, stale exclusions are relaxed so a job is never permanently
// unplaceable. Failures of relaxed placements use a SEPARATE bounded budget so
// they can never push a waiting job into terminal failure; on exhaustion the
// job returns to normal waiting and the relaxed pass re-arms after a cooldown.
const (
	relaxedExclusionMaxFailures = 3
	relaxedExclusionCooldown    = 5 * time.Minute
)

// placementScanLimit bounds the per-tick FIFO scan over a model's queued jobs
// so the dispatcher can step past one job no host can currently accept instead
// of head-of-line blocking every sibling behind it. placementScanBackoff
// prevents re-scanning an unplaceable job every 100ms tick.
const placementScanLimit = 8

// placementScanBackoff prevents re-scanning an unplaceable job every 100ms
// tick. It is a var (not a const) so tests can shrink the retry cadence:
// under a contended gate machine a freshly submitted job's first placement
// attempt often finds its instance still spawning, and a 5s rest quantizes
// every such miss into a 5s wait per test. Production default is unchanged.
var placementScanBackoff = 5 * time.Second

// ClearStaleExclusionsForHost delegates to the store, used by the host monitor
// on RECOVERED and first successful probe. Returns the count of jobs healed.
func (s *Scheduler) ClearStaleExclusionsForHost(hostID string, minAge time.Duration) (int, error) {
	return s.store.ClearExcludedHostForActiveJobs(hostID, minAge)
}

// relaxedArmed reports whether the stale-exclusion backstop may fire for a job.
// It is armed while failures are under the bound, and re-arms (with a fresh
// budget) once the cooldown elapses after the bound was hit.
func (s *Scheduler) relaxedArmed(jobID string) bool {
	s.relaxedMu.Lock()
	defer s.relaxedMu.Unlock()
	if s.relaxedFailures[jobID] < relaxedExclusionMaxFailures {
		return true
	}
	until, ok := s.relaxedDisarmed[jobID]
	if !ok || time.Now().After(until) {
		// cooldown expired (or never set) → re-arm with a fresh budget
		delete(s.relaxedFailures, jobID)
		delete(s.relaxedDisarmed, jobID)
		return true
	}
	return false
}

// relaxedDispatched reports whether the job's CURRENT in-flight dispatch placed
// via the stale-exclusion backstop. Used by tryFailover to route that dispatch's
// failures to the separate relaxed budget instead of failoverAttempts.
func (s *Scheduler) relaxedDispatched(jobID string) bool {
	s.inFlightMu.Lock()
	defer s.inFlightMu.Unlock()
	e, ok := s.inFlight[jobID]
	return ok && e.relaxed
}

// recordRelaxedFailure bumps the per-job relaxed-failure budget and disarms the
// backstop for the cooldown once the bound is hit. Returns true when disarmed.
func (s *Scheduler) recordRelaxedFailure(jobID string) (disarmed bool) {
	s.relaxedMu.Lock()
	defer s.relaxedMu.Unlock()
	s.relaxedFailures[jobID]++
	if s.relaxedFailures[jobID] >= relaxedExclusionMaxFailures {
		s.relaxedDisarmed[jobID] = time.Now().Add(relaxedExclusionCooldown)
		return true
	}
	return false
}

// routeRelaxedFailure handles a failure of a relaxed-placement dispatch (Fix 3).
// It NEVER terminal-fails the job: the failure counts against the separate
// bounded relaxed budget, the failed host's exclusion is refreshed (TouchExclusion)
// so it isn't immediately re-relaxed, and the job returns to queued for normal
// waiting. A non-failover-eligible failure (genuine job/model error, or a local
// instance) is NOT a relaxed concern and returns false so the normal terminal
// path applies — same as any job.
func (s *Scheduler) routeRelaxedFailure(job *Job, inst *Instance, cause error) bool {
	if inst == nil || !inst.isRemote() || !isRemoteAbsence(cause) {
		return false
	}
	disarmed := s.recordRelaxedFailure(job.ID)
	// Refresh the exclusion so the just-failed host is honoured as freshly
	// excluded for the next minAge window (not immediately re-relaxed).
	s.store.TouchExclusion(job.ID, inst.host)
	if hb := s.mgr.RemoteHostBudget(inst.host); hb != nil {
		hb.SetUsedGB(0)
	}
	inst.setState("error")
	if _, err := s.store.AddExcludedHost(job.ID, inst.host); err != nil {
		slog.Warn("relaxed failover: could not persist excluded host", "job", job.ID, "host", inst.host, "error", err)
	}
	if err := s.store.UpdateState(job.ID, "queued", WithClearStartedAt()); err != nil {
		slog.Warn("relaxed failover: could not requeue job", "job", job.ID, "error", err)
		return false
	}
	s.logger.Log("job.relaxed_failover", map[string]any{
		"job_id": job.ID, "model_id": job.ModelID, "from_host": inst.host,
		"reason": cause.Error(), "disarmed": disarmed,
	})
	slog.Info("relaxed-placement failover: requeued off failed host (never terminal)",
		"job", job.ID, "from_host", inst.host, "disarmed", disarmed)
	return true
}

type insufficientMemoryError struct {
	instanceID string
	neededGB   float64
	freeGB     float64
}

func (err insufficientMemoryError) Error() string {
	return fmt.Sprintf("can't load %s: need %.1fGB, only %.1fGB free", err.instanceID, err.neededGB, err.freeGB)
}

func NewScheduler(cfg *Config, store *Store, mgr *InstanceManager, logger *EventLogger, outputDir string) *Scheduler {
	inboxDir := ""
	if cfg.ShareMount != "" {
		inboxDir = filepath.Join(cfg.ShareMount, "inbox")
	}
	return &Scheduler{
		config:                   cfg,
		store:                    store,
		mgr:                      mgr,
		logger:                   logger,
		outputDir:                outputDir,
		inboxDir:                 inboxDir,
		wake:                     make(chan struct{}, 1),
		cooldownUntil:            make(map[string]time.Time),
		failureCount:             make(map[string]int),
		failurePaused:            make(map[string]time.Time),
		failureCooldownLevel:     make(map[string]int),
		loadFailureCount:         make(map[string]int),
		loadFailurePaused:        make(map[string]time.Time),
		loadFailureCooldownLevel: make(map[string]int),
		loadAttempts:             make(map[string]int),
		streamHandoffs:           make(map[string]*streamHandoff),
		inFlight:                 make(map[string]inFlightJob),
		starvedSince:             make(map[string]time.Time),
		failoverAttempts:         make(map[string]int),
		placementBackoff:         make(map[string]time.Time),
		relaxedFailures:          make(map[string]int),
		relaxedDisarmed:          make(map[string]time.Time),
	}
}

// SetLLMCache wires the content-addressed chat cache so successful async
// chat-completion jobs populate the same cache the sync path reads. Called once
// from main after the API (which owns the cache) is built.
func (s *Scheduler) SetLLMCache(c *LLMCache) {
	s.llmCache = c
}

// cacheChatResult stores a successful chat-completion job's result in the
// content-addressed cache, keyed on the job's request payload. No-op for
// non-chat job types, when caching is off, or when the result has no content.
func (s *Scheduler) cacheChatResult(job *Job, result json.RawMessage) {
	if s.llmCache == nil {
		return
	}
	if job.JobType != "chat-completion" && job.JobType != "chat-completion-stream" {
		return
	}
	key, err := s.llmCache.Key(job.Payload)
	if err != nil {
		return
	}
	if !chatResultHasContent(result) {
		return
	}
	if err := s.llmCache.Put(key, result); err != nil {
		slog.Warn("llmcache: async put failed", "job", job.ID, "error", err)
	}
}

// markInFlight records a dispatch and reserves its activeJobs slot + pressure.
// Returns false if the job already has a live dispatch — the double-dispatch
// guard. Increment of activeJobs + currentPressure is paired here so the only
// way to reserve is through the registry.
func (s *Scheduler) markInFlight(jobID string, inst *Instance, pressure float64, relaxed bool) bool {
	s.inFlightMu.Lock()
	if _, exists := s.inFlight[jobID]; exists {
		s.inFlightMu.Unlock()
		return false
	}
	inst.mu.Lock()
	if inst.state == "unloading" {
		inst.mu.Unlock()
		s.inFlightMu.Unlock()
		return false
	}
	s.inFlight[jobID] = inFlightJob{inst: inst, pressure: pressure, relaxed: relaxed}
	atomic.AddInt32(&inst.activeJobs, 1)
	inst.mu.Unlock()
	s.inFlightMu.Unlock()
	s.pressureMu.Lock()
	s.currentPressure += pressure
	s.pressureMu.Unlock()
	return true
}

// releaseInFlight removes a dispatch from the registry and releases its
// pressure reservation. Idempotent: returns (inst, true) only on the FIRST
// release for a job, so the dispatch defer and the reconciler can both call it
// without double-releasing. The caller performs the matching activeJobs
// decrement (ReleaseAndCheck) only when ok is true.
func (s *Scheduler) releaseInFlight(jobID string) (*Instance, bool) {
	return s.releaseInFlightOwned(jobID, false)
}
func (s *Scheduler) releaseInFlightOwned(jobID string, reconcile bool) (*Instance, bool) {
	s.inFlightMu.Lock()
	entry, exists := s.inFlight[jobID]
	if !exists || (reconcile && entry.inst != nil && isNInferModel(entry.inst.ModelID)) {
		s.inFlightMu.Unlock()
		return nil, false
	}
	delete(s.inFlight, jobID)
	s.inFlightMu.Unlock()

	s.pressureMu.Lock()
	s.currentPressure -= entry.pressure
	if s.currentPressure < 0 {
		s.currentPressure = 0
	}
	s.pressureMu.Unlock()
	return entry.inst, true
}

// releaseDispatchSlot drops the in-flight reservation and the activeJobs
// count. Idempotent: the post-InferRaw path and the dispatch defer both call
// it, and the reconciler may have healed the slot already.
func (s *Scheduler) releaseDispatchSlot(job *Job, inst *Instance) {
	if job == nil {
		return
	}
	if _, ok := s.releaseInFlight(job.ID); !ok {
		return
	}
	s.mgr.ReleaseAndCheck(inst)
	s.rescoreModel(job.ModelID)
}

// tryFailover handles a CONFIRMED-absence (INFRA) error from a REMOTE instance
// by transparently failing the job over to the next box, invisibly to the
// client. It is the heart of the HARD requirement "mid-job host loss is never a
// job failure".
//
// State transitions (terminal-stays-terminal still holds — the job has NO
// finished_at, so running→queued is allowed):
//  1. durably append the dead host to the job's excluded_hosts (survives crash);
//  2. mark the job running→queued and CLEAR started_at so a watchdog doesn't
//     mistake it for a stuck-scheduled job;
//  3. wake the scheduler → PickInstanceForJob walks the chain, skips the
//     excluded host, lands on the next placement (spark guaranteed last).
//
// The slot/in-flight ownership is released by the dispatch defer (idempotent),
// and the remote instance held ZERO audited VRAM so there is nothing to
// reconcile. IDEMPOTENCY: the requeue goes through UpdateState, which refuses to
// move a terminal job — so a late upstream response that already completed the
// job elsewhere can't resurrect it, and releaseInFlight ensures exactly one
// dispatch owns the slot.
//
// Returns true when failover was applied (caller must NOT fail the job). Returns
// false when the job should fail terminal: it's not remote/not INFRA, the
// instance has no eligible failover target left, or the attempt cap is hit.
func (s *Scheduler) tryFailover(job *Job, inst *Instance, cause error) bool {
	if isNInferModel(job.ModelID) {
		return false
	}
	// Fix 3: a failure of a relaxed-placement dispatch routes to the separate
	// bounded relaxed budget — never failoverAttempts — so the backstop can
	// never convert a waiting job into a terminal failure.
	if s.relaxedDispatched(job.ID) {
		return s.routeRelaxedFailure(job, inst, cause)
	}
	if inst == nil || !inst.isRemote() {
		return false
	}
	if !isRemoteAbsence(cause) {
		return false // genuine job/model error → fail terminal
	}

	s.failoverMu.Lock()
	s.failoverAttempts[job.ID]++
	attempts := s.failoverAttempts[job.ID]
	s.failoverMu.Unlock()

	if attempts > maxFailoverAttempts {
		slog.Error("failover attempt cap exceeded — failing job terminal",
			"job", job.ID, "model", job.ModelID, "attempts", attempts)
		return false
	}

	// Mark the host absent (advisory) so other scheduling decisions can avoid it
	// until a Phase-3 liveness poll clears it. Never touches the audited ledger.
	if hb := s.mgr.RemoteHostBudget(inst.host); hb != nil {
		hb.SetUsedGB(0)
	}
	inst.setState("error") // a re-pick of this host will cold-warm again

	excluded, err := s.store.AddExcludedHost(job.ID, inst.host)
	if err != nil {
		slog.Error("failover: could not persist excluded host — failing terminal",
			"job", job.ID, "host", inst.host, "error", err)
		return false
	}

	// running→queued (allowed: no finished_at). Clear started_at so the
	// scheduled-watchdog timer restarts cleanly on the next dispatch.
	if err := s.store.UpdateState(job.ID, "queued", WithClearStartedAt()); err != nil {
		slog.Error("failover: could not requeue job", "job", job.ID, "error", err)
		return false
	}

	s.logger.Log("job.failover", map[string]any{
		"job_id":         job.ID,
		"model_id":       job.ModelID,
		"from_host":      inst.host,
		"reason":         cause.Error(),
		"attempt":        attempts,
		"excluded_hosts": excluded,
	})
	slog.Warn("transparent failover: requeued job off absent host",
		"job", job.ID, "model", job.ModelID, "from_host", inst.host,
		"attempt", attempts, "excluded", excluded)

	s.Wake()
	return true
}

// DrainRemoteJobsForModel pins a model to spark by abandoning every in-flight
// remote dispatch for it: it fires the per-backend Cancel() on each remote
// instance that currently owns one of the model's jobs. Cancel makes the
// in-flight Infer return INFRA, which the dispatch path routes through
// tryFailover → running→queued + excluded_hosts → the scheduler re-picks down
// the chain (and, with remote now disabled for the model, lands on spark).
//
// Per the no-cancel-on-slow invariant, this is a DELIBERATE operator action
// (the kill-switch), distinct from cancelling a slow-but-alive request during
// normal operation: the operator has decided this model must leave remote NOW.
// Cancel leaves the detached upstream ollama call to drain harmlessly, so the
// remote runner is not wedged. Returns the number of jobs drained.
//
// It works even when the remote host is unreachable: Cancel is a local channel
// close, no network round-trip — so the kill-switch is instant regardless of LAN
// state. New jobs are already pinned to spark the moment remote_enabled is
// persisted (PickInstanceForJob honors it); this method handles only the jobs
// already running remotely.
func (s *Scheduler) DrainRemoteJobsForModel(modelID string) int {
	s.inFlightMu.Lock()
	type victim struct {
		jobID string
		inst  *Instance
	}
	var victims []victim
	for jobID, entry := range s.inFlight {
		if entry.inst != nil && entry.inst.isRemote() && entry.inst.ModelID == modelID {
			victims = append(victims, victim{jobID, entry.inst})
		}
	}
	s.inFlightMu.Unlock()

	for _, v := range victims {
		slog.Warn("kill-switch: draining in-flight remote job to spark",
			"job", v.jobID, "model", modelID, "host", v.inst.host)
		if v.inst.backend != nil {
			if err := v.inst.backend.Cancel(); err != nil {
				slog.Warn("kill-switch: cancel remote backend failed", "job", v.jobID, "error", err)
			}
		}
	}
	if len(victims) > 0 {
		s.Wake()
	}
	return len(victims)
}

// clearFailoverAttempts drops the per-job failover counter once the job reaches
// a terminal state, so the map can't grow unbounded.
func (s *Scheduler) clearFailoverAttempts(jobID string) {
	s.failoverMu.Lock()
	delete(s.failoverAttempts, jobID)
	s.failoverMu.Unlock()
}

// isInFlight reports whether a job currently has a live dispatch goroutine.
func (s *Scheduler) isInFlight(jobID string) bool {
	s.inFlightMu.Lock()
	defer s.inFlightMu.Unlock()
	_, ok := s.inFlight[jobID]
	return ok
}

// inFlightIDs returns a snapshot of the currently-dispatched job IDs.
func (s *Scheduler) inFlightIDs() []string {
	s.inFlightMu.Lock()
	defer s.inFlightMu.Unlock()
	out := make([]string, 0, len(s.inFlight))
	for id := range s.inFlight {
		out = append(out, id)
	}
	return out
}

// RegisterStreamHandoff is called by the streaming-chat API handler before it
// waits for dispatch. The returned handoff carries the instance from the
// scheduler to the handler (instCh) and the completion signal back (doneCh).
func (s *Scheduler) RegisterStreamHandoff(jobID string) *streamHandoff {
	ctx, cancel := context.WithCancel(context.Background())
	h := &streamHandoff{ctx: ctx, cancel: cancel,
		instCh:   make(chan *Instance, 1),
		doneCh:   make(chan error, 1),
		terminal: make(chan nativeStreamTerminal, 1),
	}
	s.streamMu.Lock()
	s.streamHandoffs[jobID] = h
	s.streamMu.Unlock()
	return h
}

// UnregisterStreamHandoff removes a handoff entry. Idempotent.
func (s *Scheduler) UnregisterStreamHandoff(jobID string) {
	s.streamMu.Lock()
	if h := s.streamHandoffs[jobID]; h != nil && h.cancel != nil {
		h.cancel()
	}
	delete(s.streamHandoffs, jobID)
	s.streamMu.Unlock()
}

// waitForStreamHandoff polls briefly for the API handler to register a
// handoff. Returns nil if the handler never registered (handler abandoned
// before the scheduler picked the job, or crashed).
func (s *Scheduler) cancelNativeStream(jobID string) bool {
	s.streamMu.Lock()
	defer s.streamMu.Unlock()
	h := s.streamHandoffs[jobID]
	if h == nil || h.cancel == nil {
		return false
	}
	h.cancel()
	return true
}

// Exact pre-handoff terminal publication. Do not cancel the context here:
// the HTTP waiter must observe the typed status, not race an empty 200.
type nativeStreamTerminal struct {
	status  int
	message string
}

func (s *Scheduler) nativeHandoffCurrent(jobID string, h *streamHandoff) bool {
	s.streamMu.Lock()
	defer s.streamMu.Unlock()
	return h != nil && s.streamHandoffs[jobID] == h && h.ctx != nil && h.ctx.Err() == nil
}
func (s *Scheduler) finishNativeWaiter(jobID string, h *streamHandoff, t nativeStreamTerminal) {
	s.streamMu.Lock()
	defer s.streamMu.Unlock()
	if h == nil || s.streamHandoffs[jobID] != h || h.terminal == nil {
		return
	}
	select {
	case h.terminal <- t:
	default:
	}
	delete(s.streamHandoffs, jobID)
}
func (s *Scheduler) unregisterNativeWaiter(jobID string, h *streamHandoff) {
	s.streamMu.Lock()
	defer s.streamMu.Unlock()
	if s.streamHandoffs[jobID] == h {
		delete(s.streamHandoffs, jobID)
	}
	if h != nil && h.cancel != nil {
		h.cancel()
	}
}

func (s *Scheduler) waitForStreamHandoff(jobID string, timeout time.Duration) *streamHandoff {
	deadline := time.Now().Add(timeout)
	for {
		s.streamMu.Lock()
		h := s.streamHandoffs[jobID]
		s.streamMu.Unlock()
		if h != nil {
			return h
		}
		if time.Now().After(deadline) {
			return nil
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// Wake signals the scheduler to check for new work.
func (s *Scheduler) Wake() {
	select {
	case s.wake <- struct{}{}:
	default:
	}
}

func (s *Scheduler) MarkShuttingDown() {
	s.shuttingDown.Store(true)
}

// SetDraining toggles drain mode indefinitely. While draining, the scheduler
// dispatches no new jobs; in-flight work finishes and queued work waits.
// Resuming (false) returns to normal dispatch and drops any drain lease.
func (s *Scheduler) SetDraining(on bool) {
	s.setDraining(on, 0)
}

// SetDrainingFor enters drain mode under a bounded lease. The caller is
// expected to renew the lease while it still needs the drain (a deploy renews
// on every poll). If the caller dies without resuming — a killed deploy, a
// gate deadline, SIGKILL — the lease lapses and dispatch resumes by itself
// instead of leaving the whole fleet silently wedged with a full queue and
// zero active jobs. A non-positive lease means indefinite.
func (s *Scheduler) SetDrainingFor(lease time.Duration) {
	s.setDraining(true, lease)
}

func (s *Scheduler) setDraining(on bool, lease time.Duration) {
	if on && lease > 0 {
		s.drainLeaseUntil.Store(time.Now().Add(lease).UnixNano())
	} else {
		s.drainLeaseUntil.Store(0)
	}
	prev := s.draining.Swap(on)
	if prev != on {
		slog.Info("scheduler drain mode changed", "draining", on, "lease", lease.String())
	}
}

// IsDraining reports whether drain mode is active, expiring a lapsed drain
// lease first so an abandoned deploy cannot stall the queue forever.
func (s *Scheduler) IsDraining() bool {
	if !s.draining.Load() {
		return false
	}
	deadline := s.drainLeaseUntil.Load()
	if deadline == 0 || time.Now().UnixNano() < deadline {
		return true
	}
	// Lease lapsed: nobody renewed it. Resume dispatch and say so loudly —
	// this only happens when the process that requested the drain died.
	if s.drainLeaseUntil.CompareAndSwap(deadline, 0) {
		s.draining.Store(false)
		slog.Warn("drain lease expired without renewal — resuming dispatch",
			"expired_at", time.Unix(0, deadline).UTC().Format(time.RFC3339))
	}
	return false
}

func (s *Scheduler) shouldRequeueForShutdown(err error, resp *WorkerResponse) bool {
	if !s.shuttingDown.Load() {
		return false
	}
	if err != nil {
		return true
	}
	if resp == nil {
		return false
	}
	return resp.Status == "error" && strings.Contains(resp.Error, "subprocess died")
}

func (s *Scheduler) computePriority(modelID string) float64 {
	cfg, ok := s.config.GetModel(modelID)
	if !ok {
		return 1e9
	}
	p := cfg.AvgInferenceMs
	if !s.mgr.IsLoaded(modelID) {
		p += cfg.LoadMs
	}
	return p
}

// scoreModel computes the min-mean-flow score for a model: the expected wait
// for a new job to complete, accounting for model load time amortized over the
// queued batch.
//
//	score = e_m + L_m / max(q_m, 1)
//
// where e_m is avg inference seconds (floored at 1s for unknown/zero),
// L_m is load time in seconds (0 if already loaded), and q_m is queued count.
// Lower score = schedule first.
func (s *Scheduler) scoreModel(modelID string) float64 {
	cfg, ok := s.config.GetModel(modelID)
	if !ok {
		return 1e9
	}
	e := cfg.AvgInferenceMs / 1000.0
	if e <= 0 {
		e = 1.0
	}
	var loadSec float64
	if !s.mgr.IsLoaded(modelID) {
		loadSec = cfg.LoadMs / 1000.0
	}
	counts, err := s.store.CountByState(modelID)
	queuedCount := 1
	if err == nil {
		if q := counts["queued"]; q > 0 {
			queuedCount = q
		}
	}
	return e + loadSec/float64(queuedCount)
}

// selectModelMinMeanFlow returns the model ID with the minimum scoreModel score
// among models that have queued jobs and are not excluded. On a tie (within
// 1e-9) the model whose oldest queued job was submitted earliest (largest age)
// wins. Returns "" if no eligible model exists.
func (s *Scheduler) selectModelMinMeanFlow(exclude map[string]bool) string {
	ages, _ := s.store.OldestQueuedAgeByModel()

	bestModel := ""
	bestScore := 0.0
	bestAge := 0.0

	for _, modelID := range s.config.ModelIDs() {
		if exclude[modelID] {
			continue
		}
		// Only models with queued work are candidates. OldestQueuedAgeByModel
		// already returns exactly the models that have ≥1 queued job (one row
		// per model, WHERE state='queued'), so presence in `ages` is identical
		// to queued>0 — and free. Calling CountByState(modelID) here instead
		// made the scheduler GROUP BY state over every one of that model's rows
		// (all completed history — 86k for gemma) every sweep, sorting them on
		// disk and pinning a core. See ActivePendingByModel for the same fix.
		age, hasQueued := ages[modelID]
		if !hasQueued {
			continue
		}
		score := s.scoreModel(modelID)

		if bestModel == "" {
			bestModel = modelID
			bestScore = score
			bestAge = age
			continue
		}

		if score < bestScore-1e-9 {
			bestModel = modelID
			bestScore = score
			bestAge = age
		} else if score <= bestScore+1e-9 {
			// Tie: prefer the model with the older oldest queued job (larger age).
			if age > bestAge {
				bestModel = modelID
				bestScore = score
				bestAge = age
			}
		}
	}
	return bestModel
}

// swapPatience returns the configured drain-before-swap factor: 0/unset means
// the 2.0 default, negative disables the guard.
const defaultSwapPatience = 2.0

func (s *Scheduler) swapPatience() float64 {
	p := s.config.SwapPatience
	if p == 0 {
		return defaultSwapPatience
	}
	return p
}

// canEvictForSwap reports whether instances of victimModel may be evicted to
// make room for challengerModel. A victim with no pending work is always fair
// game. A victim that still has queued/scheduled/running jobs is protected
// until the challenger's oldest queued job has waited longer than the victim's
// load cost × swap_patience — destroying a 7-minute load to run a 5-second job
// and then paying the 7 minutes again is never worth it until the challenger
// has genuinely been starved. Aging is the escape hatch: the challenger always
// wins eventually, so this converts unbounded thrash into a bounded wait.
func (s *Scheduler) canEvictForSwap(victimModelID, challengerModelID string) bool {
	patience := s.swapPatience()
	if patience < 0 {
		return true // guard disabled
	}
	counts, err := s.store.CountByState(victimModelID)
	if err != nil {
		return true // can't see the queue — don't deadlock eviction on a store error
	}
	pending := counts["queued"] + counts["scheduled"] + counts["running"]
	if pending == 0 {
		return true
	}
	victimLoadSec := 60.0 // conservative floor when load_ms is unconfigured
	if cfg, ok := s.config.GetModel(victimModelID); ok && cfg.LoadMs > 0 {
		victimLoadSec = cfg.LoadMs / 1000.0
	}
	threshold := victimLoadSec * patience
	ages, err := s.store.OldestQueuedAgeByModel()
	if err != nil {
		return true
	}
	challengerWait := ages[challengerModelID]
	if challengerWait > threshold {
		return true
	}
	slog.Info("scheduler.swap_held",
		"victim_model", victimModelID,
		"victim_pending", pending,
		"victim_load_sec", victimLoadSec,
		"challenger_model", challengerModelID,
		"challenger_wait_sec", challengerWait,
		"threshold_sec", threshold,
		"swap_patience", patience)
	s.logger.Log("scheduler.swap_held", map[string]any{
		"victim_model":        victimModelID,
		"victim_pending":      pending,
		"victim_load_sec":     victimLoadSec,
		"challenger_model":    challengerModelID,
		"challenger_wait_sec": challengerWait,
		"threshold_sec":       threshold,
		"swap_patience":       patience,
	})
	return false
}

func (s *Scheduler) rescoreModel(modelID string) {
	p := s.computePriority(modelID)
	if _, err := s.store.UpdatePriority(modelID, p); err != nil {
		slog.Warn("rescore model queue", "model", modelID, "error", err)
	}
}

func (s *Scheduler) rescoreAll() {
	for _, modelID := range s.config.ModelIDs() {
		s.rescoreModel(modelID)
	}
}

func (s *Scheduler) updateJobState(jobID, state string, opts ...func(*stateUpdate)) bool {
	if err := s.store.UpdateState(jobID, state, opts...); err != nil {
		slog.Error("update job state", "job", jobID, "state", state, "error", err)
		return false
	}
	return true
}

func (s *Scheduler) pendingJobsByModel() map[string]int {
	pending, err := s.store.ActivePendingByModel()
	if err != nil {
		return map[string]int{}
	}
	return pending
}

// failureCooldownDurations defines escalating pause durations for the inference
// circuit-breaker. The index maps to failureCooldownLevel.
var failureCooldownDurations = []time.Duration{
	30 * time.Second,
	1 * time.Minute,
	5 * time.Minute,
	15 * time.Minute,
}

// RecordSuccess resets the consecutive failure counter for a model. If the model
// is currently paused the pause is left in place — it will expire on its own.
// The failure count is cleared so the next round of failures starts fresh.
func (s *Scheduler) RecordSuccess(modelID string) {
	s.failureCountMu.Lock()
	defer s.failureCountMu.Unlock()
	s.failureCount[modelID] = 0
}

// RecordFailure increments the consecutive failure counter for a model. When the
// count reaches the threshold the model is paused for an escalating duration.
func (s *Scheduler) RecordFailure(modelID string) {
	const threshold = 10
	s.failureCountMu.Lock()
	defer s.failureCountMu.Unlock()
	s.failureCount[modelID]++
	if s.failureCount[modelID] < threshold {
		return
	}
	// Threshold reached — enter cooldown.
	level := s.failureCooldownLevel[modelID]
	if level >= len(failureCooldownDurations) {
		level = len(failureCooldownDurations) - 1
	}
	dur := failureCooldownDurations[level]
	until := time.Now().Add(dur)
	s.failurePaused[modelID] = until
	// Escalate for next time, capped at the last level.
	if s.failureCooldownLevel[modelID] < len(failureCooldownDurations)-1 {
		s.failureCooldownLevel[modelID]++
	}
	// Reset the counter so that after the pause lifts the next N failures
	// are counted fresh.
	s.failureCount[modelID] = 0
	slog.Warn("circuit-breaker: model paused after consecutive failures",
		"model", modelID,
		"threshold", threshold,
		"cooldown", dur,
		"resume_at", until.Format(time.RFC3339),
	)
}

// IsModelPaused reports whether the model's inference circuit-breaker is active.
// If the pause has expired it is cleared and (false, zero) is returned.
func (s *Scheduler) IsModelPaused(modelID string) (bool, time.Time) {
	s.failureCountMu.Lock()
	defer s.failureCountMu.Unlock()
	until, ok := s.failurePaused[modelID]
	if !ok {
		return false, time.Time{}
	}
	if time.Now().After(until) {
		delete(s.failurePaused, modelID)
		return false, time.Time{}
	}
	return true, until
}

// RecordLoadFailure increments the consecutive load failure counter for a model.
// Threshold: 3 failures → escalating pause. Queued jobs are preserved — only a
// human operator may cancel them. Pauses escalate 30s → 1m → 5m → 15m so a
// persistent failure stops spinning the scheduler but doesn't destroy user work.
func (s *Scheduler) RecordLoadFailure(modelID string) {
	const threshold = 3
	s.loadFailureCountMu.Lock()
	defer s.loadFailureCountMu.Unlock()
	s.loadFailureCount[modelID]++
	if s.loadFailureCount[modelID] < threshold {
		return
	}
	level := s.loadFailureCooldownLevel[modelID]
	if level >= len(failureCooldownDurations) {
		level = len(failureCooldownDurations) - 1
	}
	dur := failureCooldownDurations[level]
	until := time.Now().Add(dur)
	s.loadFailurePaused[modelID] = until
	if s.loadFailureCooldownLevel[modelID] < len(failureCooldownDurations)-1 {
		s.loadFailureCooldownLevel[modelID]++
	}
	s.loadFailureCount[modelID] = 0
	slog.Warn("load circuit-breaker: model paused after consecutive load failures — queue preserved",
		"model", modelID, "threshold", threshold, "cooldown", dur,
		"resume_at", until.Format(time.RFC3339))
	s.logger.Log("model.load_circuit_breaker", map[string]any{
		"model_id": modelID,
		"cooldown": dur.String(),
	})
	// NOTE: Deliberately do NOT cancel queued or following jobs here.
	// A load failure may be transient (bad deployment, missing file, dependency
	// update in progress, GPU OOM from another model). Cancelling queued work
	// destroys user data — only a human operator should decide to cancel.
	// When the cooldown expires, the next scheduling attempt tries to load again;
	// if the problem persists, the CB re-activates with a longer cooldown.
}

// RecordLoadSuccess resets the load failure counter and escalation level.
func (s *Scheduler) RecordLoadSuccess(modelID string) {
	s.loadFailureCountMu.Lock()
	defer s.loadFailureCountMu.Unlock()
	s.loadFailureCount[modelID] = 0
	s.loadFailureCooldownLevel[modelID] = 0
}

// IsModelLoadPaused reports whether the model's load circuit-breaker is active.
func (s *Scheduler) IsModelLoadPaused(modelID string) (bool, time.Time) {
	s.loadFailureCountMu.Lock()
	defer s.loadFailureCountMu.Unlock()
	until, ok := s.loadFailurePaused[modelID]
	if !ok {
		return false, time.Time{}
	}
	if time.Now().After(until) {
		delete(s.loadFailurePaused, modelID)
		return false, time.Time{}
	}
	return true, until
}

// pressureAgeRate is how fast a model's effective pressure budget grows per
// second its oldest queued job has been waiting. With rate=0.01 / s a job
// waiting 100s adds 1.0 to the budget — enough to fit a PI=1.0 "exclusive"
// model alongside any amount of low-pressure traffic.
//
// This prevents starvation: without aging, a heavy-pressure model
// (ltx2-encode at PI=1.0) is permanently blocked by any low-pressure
// traffic (gemma at PI=0.01) because cp + 1.0 > 1.0 always. With aging the
// blocked job's budget grows linearly with wait time until it fits.
const pressureAgeRate = 0.01

const (
	// vramStarvationSeconds is how long a model's oldest queued job must have
	// waited, while the model is excluded purely because its weights do not
	// fit, before the scheduler holds VRAM for it. Generous enough that normal
	// queueing behind a long job never trips it, short enough that a starved
	// model recovers in minutes rather than never. Observed 2026-09-15:
	// ltx25-denoise1 (82GB of a 90GB budget) sat unservable for 100+ minutes
	// because moondream (23.7GB) and a vision LLM (32GB) took every window the
	// instant it opened.
	vramStarvationSeconds = 240.0
	// vramClaimTTL bounds a claim so a model that can never actually fit (or a
	// queue that drains elsewhere) cannot hold memory back indefinitely. The
	// claim is renewed each tick while the starvation persists.
	vramClaimTTL = 90 * time.Second
)

// claimVRAMIfStarving holds VRAM for a model that is being kept out solely by
// memory pressure and has waited past the starvation threshold. Only one model
// holds a claim at a time (ClaimVRAMForStarvedModel enforces that), and the
// claim retires as soon as the model reserves its memory.
func (s *Scheduler) claimVRAMIfStarving(modelID string, memoryGB, oldestQueuedAge float64) {
	if oldestQueuedAge < vramStarvationSeconds {
		return
	}
	if memoryGB > s.mgr.BudgetGB() {
		return // can never fit even on an empty GPU; a claim would only stall others
	}
	// Only a model larger than everything currently resident can be losing the
	// load race — that is the failure this claim exists for. A SMALLER model
	// waiting behind a resident giant (e.g. a 32GB LLM queued while an 82GB
	// denoise legitimately runs for half an hour) is not being raced; letting it
	// claim would withhold the leftover VRAM that 1-20GB models can still use
	// and stall the whole fleet until the giant finished.
	if largest := s.mgr.LargestResidentGB(modelID); memoryGB <= largest {
		return
	}
	s.mgr.ClaimVRAMForStarvedModel(modelID, memoryGB, vramClaimTTL)
}

// conflictGroupHolds reports whether modelID (which declares a non-empty
// ConflictGroup) must be held this tick by a same-group constraint:
//   - a different member of the group currently has active (in-flight) jobs —
//     mutual exclusion, two members never run at once; or
//   - a higher-priority member (strictly lower GroupPriority) still has pending
//     work (queued/scheduled/running), so lower-priority members wait until it
//     fully drains.
func (s *Scheduler) conflictGroupHolds(modelID string, cfg ModelConfig) bool {
	for otherID, otherCfg := range s.config.CloneModels() {
		if otherID == modelID || otherCfg.ConflictGroup != cfg.ConflictGroup {
			continue
		}
		// Mutual exclusion: a different group member is actively running.
		if s.mgr.ModelActiveJobs(otherID) > 0 {
			return true
		}
		// Priority: a higher-priority member still has pending work.
		if otherCfg.GroupPriority < cfg.GroupPriority {
			if counts, err := s.store.CountByState(otherID); err == nil {
				if counts["queued"]+counts["scheduled"]+counts["running"] > 0 {
					return true
				}
			}
		}
	}
	return false
}

// getFullModels returns model IDs that are at total capacity or would exceed
// the pressure budget. bestModel is the model with the minimum mean-flow score
// (pre-computed by the caller); it is never excluded by the pressure-budget
// check so that the best-latency model always gets at least one dispatch slot.
// Pass "" to skip the pressure-bypass logic.
func (s *Scheduler) getFullModels(bestModel string) map[string]bool {
	full := make(map[string]bool)
	now := time.Now()
	s.cooldownMu.Lock()
	for modelID, until := range s.cooldownUntil {
		if now.Before(until) {
			full[modelID] = true
		} else {
			delete(s.cooldownUntil, modelID)
		}
	}
	s.cooldownMu.Unlock()

	s.pressureMu.Lock()
	cp := s.currentPressure
	s.pressureMu.Unlock()

	// Per-model oldest queued age — used to age the pressure budget so a
	// long-waiting job earns more allowance.
	ages, _ := s.store.OldestQueuedAgeByModel()

	for modelID, cfg := range s.config.CloneModels() {
		if full[modelID] {
			continue
		}
		pressureIndex := 1.0
		if cfg.PressureIndex != nil {
			pressureIndex = *cfg.PressureIndex
		}
		// A model is "remote-servable" right now if remote is allowed (kill-switch
		// off) and it has a reachable remote instance with capacity. Such a model
		// consumes ZERO spark VRAM and does not depend on a spark-local load, so
		// the two SPARK-LOCAL gates below — the load circuit-breaker and the VRAM
		// feasibility check — must not freeze it: a spark gemma load failure (e.g.
		// 90GB won't fit while ltx2 holds the GPU) otherwise pauses gemma
		// fleet-wide for minutes even though boringstack is healthy and could
		// serve every queued job.
		remoteServable := s.config.RemoteAllowedFor(modelID) && s.mgr.ModelHasReachableRemoteCapacity(modelID)
		// Check load circuit-breaker (skip for remote-servable models: the breaker
		// trips on spark-local load failures, which are irrelevant to a remote
		// placement that needs no local load).
		if paused, _ := s.IsModelLoadPaused(modelID); paused && !remoteServable {
			full[modelID] = true
			continue
		}
		// Check inference circuit-breaker
		if paused, _ := s.IsModelPaused(modelID); paused {
			full[modelID] = true
			continue
		}
		// Conflict-group mutual exclusion + intra-group priority. HARD
		// constraint — never bypassable (unlike the pressure budget). Models
		// sharing a ConflictGroup never run simultaneously; within a group a
		// lower GroupPriority runs first, so a member is held while any
		// higher-priority member still has pending work. This keeps ltx
		// denoise1 and denoise2 off the GPU at the same time (and drains all
		// denoise1 before any denoise2) while image-gen / encode, which are in
		// no group, run freely alongside either.
		if cfg.ConflictGroup != "" && s.conflictGroupHolds(modelID, cfg) {
			slog.Debug("scheduler.full: conflict-group hold",
				"model", modelID, "group", cfg.ConflictGroup, "priority", cfg.GroupPriority)
			full[modelID] = true
			continue
		}
		// Capacity check uses the instance manager (atomic counters), NOT
		// store.CountActive — they diverge during dispatch races, and the
		// dispatcher gates on PickInstance which uses HasCapacity. If we use
		// store state here, the scheduler picks a job for a model that has
		// no instance capacity, then PickInstance returns nil, then the job
		// bounces back to "queued" — and meanwhile other models with ready
		// work and loaded instances are starved.
		if !s.mgr.ModelHasAnyCapacity(modelID) {
			slog.Debug("scheduler.full: no instance with capacity",
				"model", modelID,
				"max_concurrent", cfg.MaxConcurrent, "max_instances", *cfg.MaxInstances)
			full[modelID] = true
			continue
		}
		// VRAM feasibility — a HARD physical constraint, never bypassable
		// (unlike the pressure budget below, which the best-scoring model is
		// allowed to exceed). If the model isn't already loaded it can only be
		// dispatched when its weights fit in free VRAM plus whatever idle
		// instances we could evict to make room. Without this gate the
		// scheduler commits a job to a model that physically cannot load (e.g.
		// gemma at 74.7GB while two ltx denoise stages hold the GPU), then
		// ensureLoaded fails the reservation and requeues the job on a 30s
		// cooldown — the "tries to load, fails on memory" churn — while the
		// GPU does no useful new work. We decide feasibility up front so the
		// only adapters we ever commit to loading are ones we can actually
		// load. (A loaded model trivially fits: it passed the capacity check
		// above, so its existing instance has a slot — no new load needed.)
		// A remote placement consumes ZERO spark VRAM: if the model has a
		// reachable remote instance with capacity, the job will dispatch there
		// (PickInstanceForJob walks placements remote-first), so spark's local
		// VRAM feasibility is irrelevant and must not gate it. Without this
		// bypass, a remote-offloaded model (e.g. gemma on boringstack) gets
		// starved behind local GPU pressure whenever spark is busy with CUDA
		// work — exactly the contention the offload exists to avoid.
		if !s.mgr.IsLoaded(modelID) && !remoteServable {
			freeGB := s.mgr.FreeGBFor(modelID)
			reclaimableGB := s.mgr.ReclaimableIdleGB(modelID)
			if cfg.MemoryGB > freeGB+reclaimableGB+1e-9 {
				slog.Debug("scheduler.full: model won't fit in VRAM",
					"model", modelID, "needed_gb", cfg.MemoryGB,
					"free_gb", freeGB, "reclaimable_idle_gb", reclaimableGB)
				// A model kept out on VRAM alone, whose oldest job has now waited
				// past the starvation threshold, is losing the load race rather
				// than merely queueing. Claim the memory so the next window is
				// held for it instead of being taken by the next small load.
				s.claimVRAMIfStarving(modelID, cfg.MemoryGB, ages[modelID])
				full[modelID] = true
				continue
			}
		}
		// Fix 5 (admission): a model with a reachable remote placement that has
		// capacity will dispatch off-box (zero spark GPU), so spark's local GPU
		// pressure must not gate it out of admission. remoteServable already
		// requires a reachable remote instance WITH capacity (not just the remote
		// kill-switch flag). The VRAM feasibility gate above still applies; if
		// placement ultimately falls back to spark, markInFlight charges full
		// pressure for that actual dispatch.
		if remoteServable {
			pressureIndex = 0
		}
		// Age the budget by the oldest queued job's wait time. A model with
		// queued work that's been sitting for a while gets more allowance,
		// guaranteeing eventual dispatch even under sustained low-pressure
		// load. This is the multiplier-style aging the user asked for: a job's
		// effective weight grows linearly with wait time, no thresholds.
		budget := 1.0 + ages[modelID]*pressureAgeRate
		if cp+pressureIndex > budget+1e-9 {
			// Never exclude the globally-best model from dispatch: if it won
			// on latency it must get a slot even when pressure is high.
			if modelID == bestModel {
				slog.Info("scheduler.pressure_bypass: best-scoring model allowed past budget",
					"model", modelID, "current_pressure", cp,
					"model_pressure_index", pressureIndex,
					"sum", cp+pressureIndex,
					"aged_budget", budget, "score", s.scoreModel(modelID))
				continue
			}
			slog.Debug("scheduler.full: model would exceed pressure budget",
				"model", modelID, "current_pressure", cp,
				"model_pressure_index", pressureIndex,
				"sum", cp+pressureIndex,
				"aged_budget", budget, "wait_seconds", ages[modelID])
			full[modelID] = true
		}
	}
	return full
}

// waitForInProgressLoad blocks until another goroutine's in-flight load for
// inst resolves. Returns nil once loaded, an error if the load failed or timed
// out. Used both by callers that observe state in loading/starting and by the
// loser of the loadInFlight claim race. Failing here (rather than attempting
// our own load) is deliberate: a second concurrent Load() would spawn a second
// subprocess holding GPU memory in parallel, and counting it as a load failure
// trips the dispatcher's load circuit-breaker after 3 attempts.
func (s *Scheduler) waitForInProgressLoad(inst *Instance) error {
	slog.Info("ensureLoaded.wait_for_in_progress_load", "instance", inst.InstanceID)
	deadline := time.Now().Add(10 * time.Minute)
	for time.Now().Before(deadline) {
		s2 := inst.State()
		if s2 == "loaded" {
			slog.Info("ensureLoaded.in_progress_load_completed", "instance", inst.InstanceID)
			return inst.qwenExecutionAdmission()
		}
		// A terminal state only means failure once the load owner has released
		// its claim. Otherwise we may be observing the brief window between the
		// CAS win and Spawn() flipping state to "starting".
		if (s2 == "stopped" || s2 == "error" || s2 == "unloaded") && !inst.loadInFlight.Load() {
			slog.Warn("ensureLoaded.in_progress_load_failed",
				"instance", inst.InstanceID, "final_state", s2)
			// If the owner's load failed purely because spark VRAM couldn't be
			// reserved (not a worker crash), surface that as insufficientMemoryError
			// so this waiter's job requeues to wait for VRAM rather than counting a
			// load failure toward the maxLoadAttempts terminal-fail path.
			if inst.lastLoadInsufficientMem.Load() {
				return insufficientMemoryError{
					instanceID: inst.InstanceID,
					neededGB:   inst.memoryGB,
					freeGB:     s.mgr.FreeGBFor(inst.ModelID),
				}
			}
			return fmt.Errorf("instance %s in-progress load ended in state=%s", inst.InstanceID, s2)
		}
		time.Sleep(200 * time.Millisecond)
	}
	return fmt.Errorf("instance %s still loading after 10min", inst.InstanceID)
}

// ensureLoaded makes sure an instance is loaded within the VRAM budget.
// Strategy: claim the load so two concurrent callers (the dispatch path and
// the background tryPreload goroutine racing on the same instance) can't both
// spawn a subprocess / double-reserve VRAM; then try reserve, evict idle if
// needed, retry. The loser of the claim waits for the winner's load.
func (s *Scheduler) ensureLoaded(inst *Instance) error {
	if err := inst.qwenExecutionAdmission(); err != nil {
		return err
	}
	state := inst.State()
	if state == "loaded" {
		return inst.qwenExecutionAdmission()
	}
	if state == "loading" || state == "starting" {
		return s.waitForInProgressLoad(inst)
	}
	if state != "stopped" && state != "unloaded" && state != "error" {
		// Transient (e.g. "unloading") — treat like an in-progress transition
		// rather than racing a load against it.
		return s.waitForInProgressLoad(inst)
	}

	// state is stopped/unloaded/error: exactly one goroutine performs the load.
	if !inst.loadInFlight.CompareAndSwap(false, true) {
		return s.waitForInProgressLoad(inst)
	}
	defer inst.loadInFlight.Store(false)
	// A stale stopped/error snapshot may have been followed by another
	// successful load before we won this CAS. Never reload a now-resident
	// worker (especially one that has just been locked).
	state = inst.State()
	if state == "loaded" {
		return inst.qwenExecutionAdmission()
	}
	if state != "stopped" && state != "unloaded" && state != "error" {
		return fmt.Errorf("instance %s no longer eligible for a new load (state=%s)", inst.InstanceID, state)
	}
	// Fresh attempt: clear any stale VRAM-insufficiency marker from a prior load.
	inst.lastLoadInsufficientMem.Store(false)

	{
		needed := inst.memoryGB
		freeGB := s.mgr.FreeGBFor(inst.ModelID)

		slog.Info("ensureLoaded: need VRAM", "instance", inst.InstanceID,
			"needed_gb", needed, "free_gb", freeGB, "state", state)

		if state == "error" {
			if isManagedNativeModel(inst.ModelID) {
				if err := inst.qwenExecutionAdmission(); err != nil {
					return err
				}
			} else {
				s.mgr.ReleaseMemoryFor(inst)
			}
		}

		// Try reserve
		if !s.mgr.ReserveMemoryFor(inst, needed) {
			// Min-mean-flow eviction: before falling back to the queue-aware
			// evictor, try to drain any loaded idle instance that belongs to a
			// model with a WORSE (higher) score than the one we're loading.
			// Running jobs are protected by the ActiveJobs() == 0 guard so we
			// never preempt in-flight work.
			wantedScore := s.scoreModel(inst.ModelID)
			for _, candidateModelID := range s.config.ModelIDs() {
				if candidateModelID == inst.ModelID {
					continue
				}
				if s.mgr.FreeGBFor(inst.ModelID) >= needed {
					break
				}
				if s.scoreModel(candidateModelID) <= wantedScore {
					continue
				}
				for _, inst2 := range s.mgr.GetModelInstances(candidateModelID) {
					if s.mgr.FreeGBFor(inst.ModelID) >= needed {
						break
					}
					if inst2.State() != "loaded" {
						continue
					}
					if inst2.ActiveJobs() > 0 {
						continue
					}
					if inst2.isRemote() {
						continue // remote holds zero spark VRAM; draining it frees nothing
					}
					if inst2.residencyProtected() || !s.canEvictForSwap(candidateModelID, inst.ModelID) {
						continue
					}
					slog.Info("ensureLoaded: draining idle worse-scoring model",
						"evicting_model", candidateModelID,
						"evicting_instance", inst2.InstanceID,
						"for_model", inst.ModelID,
						"candidate_score", s.scoreModel(candidateModelID),
						"wanted_score", wantedScore)
					if err := inst2.Unload(); err != nil {
						slog.Warn("ensureLoaded: drain unload failed",
							"instance", inst2.InstanceID, "error", err)
						continue
					}
					s.logger.Log("model.evict_done", map[string]any{
						"model_id":    candidateModelID,
						"instance_id": inst2.InstanceID,
						"reason":      "min_mean_flow_drain",
						"freed_gb":    inst2.memoryGB,
					})
					s.rescoreModel(candidateModelID)
				}
			}

			// Evict idle models. Use the queue-aware evictor so that a model
			// which still has queued/running work is preserved over a model
			// with nothing waiting for it.
			deficit := needed - s.mgr.FreeGBFor(inst.ModelID)
			if deficit > 0 {
				queuedJobs := make(map[string]int)
				for _, modelID := range s.config.ModelIDs() {
					counts, err := s.store.CountByState(modelID)
					if err != nil {
						continue
					}
					queuedJobs[modelID] = counts["queued"] + counts["scheduled"] + counts["running"]
				}
				slog.Info("ensureLoaded: evicting idle models", "instance", inst.InstanceID, "deficit_gb", deficit)
				allowQueued := func(victimModelID string) bool {
					return s.canEvictForSwap(victimModelID, inst.ModelID)
				}
				if _, err := s.mgr.EvictForGBWithQueueInfo(deficit, queuedJobs, allowQueued); err != nil {
					slog.Warn("ensureLoaded: queue-aware eviction insufficient",
						"instance", inst.InstanceID, "error", err)
				}
			}

			// Retry
			if !s.mgr.ReserveMemoryFor(inst, needed) {
				slog.Warn("ensureLoaded: can't reserve VRAM after eviction",
					"instance", inst.InstanceID, "needed_gb", needed, "free_gb", s.mgr.FreeGBFor(inst.ModelID))
				// Mark so a concurrent waiter (loser of the loadInFlight CAS) returns
				// insufficientMemoryError too, and requeues instead of failing.
				inst.lastLoadInsufficientMem.Store(true)
				return insufficientMemoryError{
					instanceID: inst.InstanceID,
					neededGB:   needed,
					freeGB:     s.mgr.FreeGBFor(inst.ModelID),
				}
			}
		}

		slog.Info("ensureLoaded: VRAM reserved, loading model",
			"instance", inst.InstanceID, "memory_gb", needed)
		s.logger.Log("model.load_start", map[string]any{
			"model_id":    inst.ModelID,
			"instance_id": inst.InstanceID,
			"memory_gb":   inst.memoryGB,
		})

		// Route through the backend seam: LocalProcBackend.Load delegates to
		// inst.Load (byte-identical to before), while a remote instance warms
		// the ollama model over HTTP. A remote warm that hits CONFIRMED absence
		// returns an INFRA error; ensureLoaded surfaces it and the dispatch path
		// fails the load over to the next placement.
		if err := inst.backend.Load("cuda"); err != nil {
			var held qwenResidencyStillHeldError
			if !errors.As(err, &held) {
				s.mgr.ReleaseMemoryFor(inst)
			}
			slog.Error("ensureLoaded: load failed", "instance", inst.InstanceID, "error", err)
			s.logger.Log("model.load_error", map[string]any{
				"model_id":    inst.ModelID,
				"instance_id": inst.InstanceID,
				"error":       err.Error(),
			})
			return err
		}

		slog.Info("ensureLoaded: model loaded successfully", "instance", inst.InstanceID)
		s.logger.Log("model.load_done", map[string]any{
			"model_id":    inst.ModelID,
			"instance_id": inst.InstanceID,
			"memory_gb":   inst.memoryGB,
		})
		s.mgr.AuditVRAMConsistency("post-load:" + inst.InstanceID)
		s.rescoreModel(inst.ModelID)
	}

	return nil
}

// dispatchJobToInstance loads the instance and runs inference.
// activeJobs and currentPressure are already incremented by the caller.
// This function owns both reservations and releases them when done.
func (s *Scheduler) dispatchJobToInstance(job *Job, inst *Instance, pressure float64) {
	var nativeWaiter *streamHandoff
	var enteredStream bool
	defer func() {
		// Catch any unexpected panic so a single bad job can never crash the server.
		if r := recover(); r != nil {
			slog.Error("panic in dispatchJobToInstance — recovered", "panic", r, "job", job.ID, "model", job.ModelID)
			s.logger.Log("job.panic", map[string]any{"job_id": job.ID, "model_id": job.ModelID, "panic": fmt.Sprintf("%v", r)})
			if err := s.store.UpdateState(job.ID, "failed", WithError(fmt.Sprintf("internal panic: %v", r))); err != nil {
				slog.Error("mark panicked job failed", "job", job.ID, "error", err)
			}
			if isNInferModel(job.ModelID) && !enteredStream {
				if nativeWaiter == nil {
					s.streamMu.Lock()
					nativeWaiter = s.streamHandoffs[job.ID]
					s.streamMu.Unlock()
				}
				s.finishNativeWaiter(job.ID, nativeWaiter, nativeStreamTerminal{503, "NInfer dispatch failed"})
			}
		}
		// Idempotent with the early release after InferRaw returns.
		s.releaseDispatchSlot(job, inst)
	}()

	slog.Info("dispatching job", "job_id", job.ID, "model", job.ModelID, "instance", inst.InstanceID)
	s.logger.Log("job.scheduled", map[string]any{"job_id": job.ID, "model_id": job.ModelID, "instance_id": inst.InstanceID})

	if isNInferModel(job.ModelID) {
		nativeWaiter = s.waitForStreamHandoff(job.ID, 5*time.Second)
		if !s.nativeHandoffCurrent(job.ID, nativeWaiter) {
			s.updateJobState(job.ID, "cancelled", WithFinishedAt(nowTS()))
			return
		}
		if job.JobType != "chat-completion-stream" || inst.isRemote() || inst.ModelID != job.ModelID {
			s.updateJobState(job.ID, "failed", WithError("NInfer requires exact native local stream"), WithFinishedAt(nowTS()))
			s.finishNativeWaiter(job.ID, nativeWaiter, nativeStreamTerminal{503, "NInfer requires exact native local stream"})
			return
		}
	}

	// Ensure loaded
	if err := s.ensureLoaded(inst); err != nil {
		if isNInferModel(job.ModelID) && !s.nativeHandoffCurrent(job.ID, nativeWaiter) {
			s.updateJobState(job.ID, "cancelled", WithFinishedAt(nowTS()))
			return
		}
		if _, ok := err.(insufficientMemoryError); ok {
			slog.Warn("can't load instance yet, leaving job queued until memory is available",
				"instance", inst.InstanceID, "job", job.ID, "error", err)
			if updateErr := s.store.UpdateState(job.ID, "queued", WithClearStartedAt()); updateErr != nil {
				slog.Error("requeue job after memory shortage", "job", job.ID, "error", updateErr)
				if isNInferModel(job.ModelID) {
					s.finishNativeWaiter(job.ID, nativeWaiter, nativeStreamTerminal{503, "NInfer queue unavailable"})
					return
				}
			}
			s.cooldownMu.Lock()
			s.cooldownUntil[job.ModelID] = time.Now().Add(30 * time.Second)
			s.cooldownMu.Unlock()
			return
		}

		// A remote warm that hit CONFIRMED absence (host gone before it could
		// even load) is transparent failover, not a job failure: exclude the
		// host and requeue so the next placement picks it up.
		if isNInferModel(job.ModelID) {
			s.updateJobState(job.ID, "failed", WithError("NInfer managed load failed"), WithFinishedAt(nowTS()))
			s.finishNativeWaiter(job.ID, nativeWaiter, nativeStreamTerminal{503, "NInfer managed load failed"})
			return
		}
		if s.tryFailover(job, inst, err) {
			return
		}

		s.loadAttemptsMu.Lock()
		s.loadAttempts[job.ID]++
		attempts := s.loadAttempts[job.ID]
		s.loadAttemptsMu.Unlock()

		s.RecordLoadFailure(job.ModelID)
		s.cooldownMu.Lock()
		s.cooldownUntil[job.ModelID] = time.Now().Add(5 * time.Second)
		s.cooldownMu.Unlock()

		if attempts >= maxLoadAttempts {
			errMsg := fmt.Sprintf("load failed after %d attempts: %s", attempts, err)
			slog.Error("giving up on job after repeated load failures",
				"instance", inst.InstanceID, "job", job.ID, "attempts", attempts, "error", err)
			if updateErr := s.store.UpdateState(job.ID, "failed", WithError(errMsg), WithFinishedAt(nowTS())); updateErr != nil {
				slog.Error("mark job failed after load retries", "job", job.ID, "error", updateErr)
			}
			if n := s.store.ResolveFollowers(job.ID, "failed", nil, errMsg, s.outputDir); n > 0 {
				slog.Info("resolved follower jobs", "original", job.ID, "followers", n, "state", "failed")
			}
			s.logger.Log("job.failed", map[string]any{
				"job_id":   job.ID,
				"model_id": job.ModelID,
				"error":    errMsg,
				"attempts": attempts,
			})
			s.loadAttemptsMu.Lock()
			delete(s.loadAttempts, job.ID)
			s.loadAttemptsMu.Unlock()
			s.cleanupJobInbox(job)
			return
		}

		slog.Warn("can't load instance, requeueing",
			"instance", inst.InstanceID, "job", job.ID, "attempt", attempts, "error", err)
		if updateErr := s.store.UpdateState(job.ID, "queued", WithClearStartedAt()); updateErr != nil {
			slog.Error("requeue job after load failure", "job", job.ID, "error", updateErr)
		}
		return
	}
	s.loadAttemptsMu.Lock()
	delete(s.loadAttempts, job.ID)
	s.loadAttemptsMu.Unlock()
	s.RecordLoadSuccess(job.ModelID)

	if isNInferModel(job.ModelID) && !s.nativeHandoffCurrent(job.ID, nativeWaiter) {
		s.updateJobState(job.ID, "cancelled", WithFinishedAt(nowTS()))
		return
	}
	// Mark running
	now := nowTS()
	if err := s.store.UpdateState(job.ID, "running", WithStartedAt(now)); err != nil {
		slog.Error("mark dispatched job running", "job", job.ID, "error", err)
		if isNInferModel(job.ModelID) {
			s.finishNativeWaiter(job.ID, nativeWaiter, nativeStreamTerminal{503, "NInfer dispatch failed"})
		}
		return
	}
	s.logger.Log("job.started", map[string]any{
		"job_id":      job.ID,
		"model_id":    job.ModelID,
		"instance_id": inst.InstanceID,
	})

	// Streaming chat goes through the queue like everything else. The API
	// handler did the SSE proxying; the scheduler just holds the slot until
	// the handler signals done. Same activeJobs accounting as any other job.
	if job.JobType == "chat-completion-stream" {
		if isNInferModel(job.ModelID) {
			enteredStream = true
			s.dispatchStreamHandoffOwned(job, inst, nativeWaiter)
		} else {
			s.dispatchStreamHandoff(job, inst)
		}
		return
	}

	// Run inference (blocking) — we use InferRaw which skips activeJobs management
	jobDir := filepath.Join(s.outputDir, "jobs", job.ID)
	if err := os.MkdirAll(jobDir, 0o755); err != nil {
		slog.Error("create job output directory", "job", job.ID, "error", err)
		s.updateJobState(job.ID, "failed", WithError(err.Error()), WithFinishedAt(nowTS()))
		return
	}

	// The timeout belongs to the exact local pending request, not the
	// mutable Instance shell or a reusable job ID. The local adapter
	// installs it at pending registration and rechecks the same channel.
	jobCfg, _ := s.config.GetModel(job.ModelID)
	start := time.Now()
	var resp *WorkerResponse
	var err error
	if local, ok := inst.backend.(*LocalProcBackend); ok && jobCfg.MaxRuntimeSec > 0 {
		runtimeSec := jobCfg.MaxRuntimeSec
		resp, err = local.inst.inferRawTimed(job.ID, job.JobType, job.Payload, jobDir, time.Duration(runtimeSec)*time.Second, func() {
			slog.Warn("inference timeout — killed current worker", "job", job.ID, "instance", inst.InstanceID)
			s.logger.Log("job.timeout", map[string]any{"job_id": job.ID, "model_id": job.ModelID, "instance_id": inst.InstanceID, "max_runtime_seconds": runtimeSec})
		})
	} else {
		resp, err = inst.backend.InferRaw(job.ID, job.JobType, job.Payload, jobDir)
	}
	elapsed := time.Since(start).Seconds()
	// The worker has returned, or the call failed closed. It is idle and
	// waiting for the next command. Drop the slot before any share or DB
	// work so a stalled Stat, relocate, or sqlite write cannot look like a
	// hung GPU job. 2026-09-22 job 633b27a52464: result.mp4 was on disk at
	// 13:06Z and completion was not logged until 13:24Z; the idle watchdog
	// killed the live worker in that window.
	s.releaseDispatchSlot(job, inst)

	// Transparent mid-job failover: a CONFIRMED-absence error from a remote
	// instance requeues the job (excluded_hosts + running→queued) instead of
	// failing it. The client (waiting on poll/stream) sees no error — the next
	// box answers. IDEMPOTENCY: a late upstream response can't resurrect the job
	// because UpdateState refuses terminal→active and only one dispatch owns the
	// slot.
	noNativeRetry := isQwenProfileModel(job.ModelID) && (errors.Is(err, errNativeQwenCommandPoisoned) || errors.Is(err, errNativeQwenOversize))
	if err != nil && !noNativeRetry && s.tryFailover(job, inst, err) {
		s.cleanupJobInbox(job)
		return
	}

	if !noNativeRetry && s.shouldRequeueForShutdown(err, resp) {
		s.updateJobState(job.ID, "queued", WithClearStartedAt())
		s.logger.Log("job.requeued", map[string]any{
			"job_id":            job.ID,
			"model_id":          job.ModelID,
			"reason":            "arbiter shutdown",
			"inference_seconds": elapsed,
		})
		slog.Warn("requeueing job due to shutdown", "job", job.ID, "model", job.ModelID)
		return
	}

	if err != nil {
		errMsg := fmt.Sprintf("inference error: %s", err)
		s.updateJobState(job.ID, "failed", WithError(errMsg), WithFinishedAt(nowTS()))
		if n := s.store.ResolveFollowers(job.ID, "failed", nil, errMsg, s.outputDir); n > 0 {
			slog.Info("resolved follower jobs", "original", job.ID, "followers", n, "state", "failed")
		}
		s.logger.Log("job.failed", map[string]any{
			"job_id":            job.ID,
			"model_id":          job.ModelID,
			"error":             errMsg,
			"inference_seconds": elapsed,
		})
		slog.Error("job failed", "job", job.ID, "error", err)
		if !errors.Is(err, errNativeQwenOversize) && !isClientError(errMsg) {
			s.RecordFailure(job.ModelID)
		}
		s.cleanupJobInbox(job)
		s.clearFailoverAttempts(job.ID)
		return
	}

	// Job reached a terminal worker response (completed/cancelled/error) — the
	// failover counter is no longer needed.
	s.clearFailoverAttempts(job.ID)

	// Fail closed on a vanished output artifact. A worker can report success
	// after writing its result, but a CIFS reconnect can drop the write
	// server-side after close() returned — and completing anyway poisons the
	// dedup cache with a bodyless result that is replayed forever as instant
	// "completed" jobs whose output never materializes (2026-09-14
	// ltx25-denoise1 incident). Convert to an error so the normal failure
	// path (job state, follower promotion, circuit breaker) applies.
	if resp != nil {
		if name := fileArtifactName(resp.Result); name != "" {
			artifact := filepath.Join(jobDir, name)
			if info, statErr := os.Stat(artifact); statErr != nil || info.Size() == 0 {
				detail := ""
				if statErr != nil {
					detail = fmt.Sprintf(": %v", statErr)
				}
				resp.Status = "error"
				resp.Error = fmt.Sprintf("output artifact missing or empty after completion: %s%s", artifact, detail)
			}
		}
	}

	switch resp.Status {
	case "cancelled":
		s.updateJobState(job.ID, "cancelled", WithFinishedAt(nowTS()))
		s.logger.Log("job.cancelled", map[string]any{"job_id": job.ID, "model_id": job.ModelID})
		s.cleanupJobInbox(job)
		// Cancellation is intentional — don't penalise the model.
	case "error":
		s.updateJobState(job.ID, "failed", WithError(resp.Error), WithFinishedAt(nowTS()))
		s.logger.Log("job.failed", map[string]any{
			"job_id":            job.ID,
			"model_id":          job.ModelID,
			"error":             resp.Error,
			"inference_seconds": elapsed,
		})
		if !isClientError(resp.Error) {
			s.RecordFailure(job.ModelID)
		}
		s.cleanupJobInbox(job)
	default:
		// Relocate the job output to the share mount so spark's local disk
		// doesn't accumulate result files. Done before persisting state so
		// the stored result reflects the final path.
		newDir := relocateJobOutput(s.config, job.ID, jobDir)
		if newDir != jobDir {
			resp.Result = rewriteResultPaths(resp.Result, jobDir, newDir)
		}
		s.updateJobState(job.ID, "completed", WithResult(resp.Result), WithFinishedAt(nowTS()))
		s.cacheChatResult(job, resp.Result)
		rssEntry := map[string]any{
			"job_id":            job.ID,
			"model_id":          job.ModelID,
			"inference_seconds": elapsed,
		}
		if rss := inst.RSSAnon(); rss > 0 {
			rssEntry["worker_rss_anon_mb"] = rss
		}
		if newDir != jobDir {
			rssEntry["output_relocated_to"] = newDir
		}
		s.logger.Log("job.completed", rssEntry)
		s.RecordSuccess(job.ModelID)
		// Feed the real execution time into the persisted per-model rolling
		// average that drives the dashboard ETA. Only successful completions
		// count — failures/cancellations aren't representative of action cost.
		if err := s.store.RecordActionDuration(job.ModelID, elapsed); err != nil {
			slog.Warn("failed to record action duration", "model", job.ModelID, "error", err)
		}
		s.cleanupJobInbox(job)
	}

	// Resolve any follower jobs
	if resp != nil {
		var finalState string
		var finalResult *json.RawMessage
		var finalErr string
		switch resp.Status {
		case "cancelled":
			finalState = "cancelled"
		case "error":
			finalState = "failed"
			finalErr = resp.Error
		default:
			finalState = "completed"
			finalResult = &resp.Result
		}
		if n := s.store.ResolveFollowers(job.ID, finalState, finalResult, finalErr, s.outputDir); n > 0 {
			slog.Info("resolved follower jobs", "original", job.ID, "followers", n, "state", finalState)
		}
	}

	s.Wake() // check for more work
}

// dispatchStreamHandoff hands the picked instance to the API handler that's
// waiting on a chat-completion-stream job, then blocks until the handler
// reports the SSE stream is finished. The slot is held for the entire
// duration via the same activeJobs reservation as any other job.
func (s *Scheduler) dispatchStreamHandoff(job *Job, inst *Instance) {
	s.dispatchStreamHandoffOwned(job, inst, nil)
}
func (s *Scheduler) dispatchStreamHandoffOwned(job *Job, inst *Instance, nativeWaiter *streamHandoff) {
	const handoffWait = 5 * time.Second
	const streamMax = 30 * time.Minute

	h := nativeWaiter
	if isNInferModel(job.ModelID) {
		if !s.nativeHandoffCurrent(job.ID, h) {
			s.updateJobState(job.ID, "cancelled", WithFinishedAt(nowTS()))
			return
		}
	} else {
		h = s.waitForStreamHandoff(job.ID, handoffWait)
	}
	if h == nil {
		if requiresNativeDirectStream(job.ModelID) {
			if current, err := s.store.GetJob(job.ID); err == nil && current != nil &&
				(current.State == "cancelled" || current.State == "failed" || current.State == "completed") {
				return
			}
		}
		errMsg := "stream handler did not register handoff"
		s.updateJobState(job.ID, "failed", WithError(errMsg), WithFinishedAt(nowTS()))
		s.logger.Log("job.failed", map[string]any{
			"job_id": job.ID, "model_id": job.ModelID, "error": errMsg,
		})
		slog.Warn("stream handoff timeout — handler abandoned", "job", job.ID)
		return
	}
	if isNInferModel(job.ModelID) {
		defer s.unregisterNativeWaiter(job.ID, h)
	} else {
		defer s.UnregisterStreamHandoff(job.ID)
	}

	// Hand the instance to the API handler.
	h.instCh <- inst

	// Wait for the handler to finish proxying SSE (or error / disconnect).
	start := time.Now()
	select {
	case err := <-h.doneCh:
		elapsed := time.Since(start).Seconds()
		if err != nil {
			if requiresNativeDirectStream(job.ModelID) {
				if errors.Is(err, errNativeQwenAbandoned) || errors.Is(err, context.Canceled) {
					s.updateJobState(job.ID, "cancelled", WithFinishedAt(nowTS()))
					return
				}
				if errors.Is(err, errNativeQwenQueueTimeout) {
					s.updateJobState(job.ID, "failed", WithError("queued >15min waiting for slot"), WithFinishedAt(nowTS()))
					return
				}
			}
			// Transparent failover for a REMOTE buffered stream: if the remote
			// call hit CONFIRMED absence, the handler had NOT written any client
			// bytes yet (buffer-on-remote/replay-from-spark), so requeuing to the
			// next box is invisible to the client. tryFailover requeues with
			// excluded_hosts; the new dispatch creates a fresh stream handoff.
			if !requiresNativeDirectStream(job.ModelID) && s.tryFailover(job, inst, err) {
				return
			}
			errMsg := fmt.Sprintf("stream error: %s", err)
			s.updateJobState(job.ID, "failed", WithError(errMsg), WithFinishedAt(nowTS()))
			s.logger.Log("job.failed", map[string]any{
				"job_id": job.ID, "model_id": job.ModelID,
				"error": errMsg, "inference_seconds": elapsed,
			})
			s.RecordFailure(job.ModelID)
			s.clearFailoverAttempts(job.ID)
			return
		}
		s.updateJobState(job.ID, "completed", WithFinishedAt(nowTS()))
		s.logger.Log("job.completed", map[string]any{
			"job_id": job.ID, "model_id": job.ModelID,
			"inference_seconds": elapsed, "stream": true,
		})
		s.RecordSuccess(job.ModelID)
		if err := s.store.RecordActionDuration(job.ModelID, elapsed); err != nil {
			slog.Warn("failed to record action duration", "model", job.ModelID, "error", err)
		}
		s.clearFailoverAttempts(job.ID)
	case <-time.After(streamMax):
		if isNInferModel(job.ModelID) && h.cancel != nil {
			h.cancel()
			s.updateJobState(job.ID, "failed", WithError("native stream deadline exceeded; slot retained until handler exits"), WithFinishedAt(nowTS()))
			slog.Warn("native stream quarantined; slot retained pending handler completion", "job", job.ID, "instance", inst.InstanceID)
			// The HTTP transport has its own 25-minute context deadline.
			// If kernel I/O or a noncooperative handler still prevents exit,
			// there is no positive physical proof allowing us to release.
			// Reconciliation must not equate the terminal DB row with
			// retirement. Only actual owner return permits dispatcher defer.
			<-h.doneCh
			return
		}
		errMsg := fmt.Sprintf("stream exceeded %s", streamMax)
		s.updateJobState(job.ID, "failed", WithError(errMsg), WithFinishedAt(nowTS()))
		s.logger.Log("job.failed", map[string]any{
			"job_id": job.ID, "model_id": job.ModelID, "error": errMsg,
		})
		s.RecordFailure(job.ModelID)
		slog.Warn("stream handoff timeout — handler stuck", "job", job.ID)
	}
}

// requeueNoInstance puts a picked job back on the queue when no instance can
// host it (every placement absent, kill-switched, excluded, or at capacity) and
// puts its model on a short dispatch cooldown. Without the cooldown the 100ms
// tick re-picks this same oldest job forever — a ~10/sec hot loop that also
// starves every other model queued behind the unschedulable one. The cooldown
// marks the model "full" for a few seconds so the rest of the queue keeps
// flowing while the blocking condition clears; a host recovery wakes the
// scheduler explicitly, so added latency on recovery stays near zero.
func (s *Scheduler) requeueNoInstance(job *Job) {
	// Fix 6: capture WHY placement failed in ONE log line so the next incident
	// isn't an hour of log archaeology — exclusions (with which are stale /
	// relaxable), the placement chain, and spark's free/reclaimable VRAM at the
	// moment of failure. Also emit a structured event for alerting.
	mc, mcOK := s.config.GetModel(job.ModelID)
	placements := "unknown"
	if mcOK {
		placements = fmt.Sprint(mc.PlacementsOrDefault())
	}
	stale := make([]string, 0, len(job.ExcludedHosts))
	for _, h := range job.ExcludedHosts {
		if s.store.ExclusionIsStale(job.ID, h, staleExclusionMinAge) {
			stale = append(stale, h)
		}
	}
	freeGB := s.mgr.FreeGB()
	reclaimGB := s.mgr.ReclaimableIdleGB(job.ModelID)
	slog.Info("scheduler.requeue: no instance available",
		"job", job.ID, "model", job.ModelID,
		"placements", placements,
		"excluded_hosts", job.ExcludedHosts,
		"stale_exclusions", stale,
		"remote_enabled", s.config.RemoteAllowedFor(job.ModelID),
		"free_gb", freeGB, "reclaimable_idle_gb", reclaimGB,
		"reason", "all eligible hosts at max_concurrent, excluded, or absent")
	s.logger.Log("scheduler.job_placement_blocked", map[string]any{
		"job_id": job.ID, "model_id": job.ModelID,
		"placements": placements, "excluded_hosts": job.ExcludedHosts,
		"stale_exclusions": stale, "remote_enabled": s.config.RemoteAllowedFor(job.ModelID),
		"free_gb": freeGB, "reclaimable_idle_gb": reclaimGB,
	})
	s.updateJobState(job.ID, "queued", WithClearStartedAt())
	s.cooldownMu.Lock()
	s.cooldownUntil[job.ModelID] = time.Now().Add(3 * time.Second)
	s.cooldownMu.Unlock()
}

// tryPreload speculatively loads the next needed instance in the background.
// tryPreload speculatively loads every model that has queued work and fits
// in remaining free VRAM. Spare GPU memory is wasted memory — if there's
// room for the next thing we're going to need, load it now while the current
// thing is processing. The dispatcher will pick it up the moment a slot
// opens, no cold-start latency on the critical path.
//
// Greedy by design: iterates all distinct models with pending work, loading
// each that has an unloaded/stopped instance and fits. Multiple loads may
// kick off in parallel; ensureLoaded's reservation path is atomic so the
// race is benign — at worst one of them backs off when the budget is hit.
func (s *Scheduler) tryPreload() {
	pending := s.pendingJobsByModel()
	if len(pending) == 0 {
		return
	}

	// Reserve a small buffer so a real dispatch about to need VRAM isn't
	// starved by speculative loads. 1GB is enough for small adapters.
	const reserveBufferGB = 1.0

	for modelID, count := range pending {
		if isNInferModel(modelID) {
			continue
		} // only an actual owned stream handoff may start NInfer
		if count == 0 {
			continue
		}
		// Skip models the scheduler can't touch right now (circuit breakers,
		// pressure budget). We deliberately do NOT use getFullModels here —
		// "full" excludes models at MaxConcurrent, but those still have
		// loaded instances; preloading them is a no-op anyway because their
		// instances are already loaded. We just want to find unloaded
		// instances we can warm up.
		if paused, _ := s.IsModelLoadPaused(modelID); paused {
			continue
		}
		inst := s.mgr.PickInstance(modelID)
		if inst == nil {
			continue
		}
		// PickInstance is host-blind; never speculatively warm an instance on a
		// confirmed-absent host — the load fails instantly (connection refused)
		// and the health watchdog then churns the instance error→reset forever.
		if inst.isRemote() && !s.mgr.hostReachable(inst.host) {
			continue
		}
		// Fix 7: never speculatively warm a spark-LOCAL instance of a model that
		// has a reachable remote placement with capacity — the remote will serve
		// the queued work off-box, and a speculative local load only burns spark
		// VRAM (and may evict a real local workload to make room for it).
		if !inst.isRemote() && s.config.RemoteAllowedFor(modelID) && s.mgr.ModelHasReachableRemoteCapacity(modelID) {
			continue
		}
		// Fix 8: never speculatively warm a lower-preference remote placement
		// when no_remote_spill is true and a higher-preference remote is
		// reachable. The dispatcher would skip this host anyway, so warming it
		// only wastes resources on the fallback machine.
		if inst.isRemote() && s.mgr.hasReachableHigherPreferenceRemote(modelID, inst.host) {
			continue
		}
		state := inst.State()
		if state == "loaded" || state == "loading" {
			continue
		}
		freeGB := s.mgr.FreeGB() - reserveBufferGB
		if freeGB < inst.memoryGB {
			continue
		}
		slog.Info("preloading next-needed model",
			"instance", inst.InstanceID, "memory_gb", inst.memoryGB,
			"free_gb_after_buffer", freeGB, "queued_jobs", count)
		go func(i *Instance) {
			if err := s.ensureLoaded(i); err != nil {
				slog.Debug("preload failed", "instance", i.InstanceID, "error", err)
			}
		}(inst)
	}
}

// Run is the main scheduler loop.
func (s *Scheduler) Run(ctx context.Context) {
	slog.Info("scheduler started")
	s.rescoreAll()

	ticker := time.NewTicker(100 * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			slog.Info("scheduler stopped")
			return
		case <-s.wake:
		case <-ticker.C:
		}

		// Drain mode: start no new work. In-flight jobs finish on their own
		// goroutines; queued jobs stay queued for after the restart. We skip
		// eviction too — no need to churn VRAM while winding down.
		if s.IsDraining() {
			continue
		}

		// A parked model (max_instances=0) with queued work can never drain;
		// scale it back up once the backlog outlives the grace period.
		s.autoWakeParkedModels()

		// Real queued work outranks warm residency. If there is backlog for any
		// model, immediately evict loaded idle models that have zero pending
		// work instead of waiting for keepalive expiry or explicit VRAM pressure.
		if evicted, err := s.mgr.EvictIdleNoQueueModels(s.pendingJobsByModel()); err == nil && evicted > 0 {
			s.rescoreAll()
		}

		// Select the model with the minimum mean-flow score (SPT + amortized
		// load cost) across all models with queued work. This selection is done
		// BEFORE getFullModels so that we can pass the winner to getFullModels,
		// which exempts it from the pressure-budget exclusion. Computing it
		// first (without the full-model set) avoids a second DB-query round-trip
		// inside getFullModels and keeps the hot path at the same query count as
		// the original FCFS implementation.
		bestModel := s.selectModelMinMeanFlow(nil)

		// Pick and dispatch one job at a time
		full := s.getFullModels(bestModel)

		// Fall back to FCFS PickNextJob if the best model was excluded by some
		// hard constraint (cooldown, circuit-breaker, capacity) or if no model
		// was selected. The full set has bestModel exempted from the pressure
		// check, but it can still be excluded by the hard constraints above.
		// Fix 4: bounded FIFO scan for the best model. Dispatch the first job that
		// places, STEPPING PAST an unplaceable one (all-hosts-excluded, cooldown,
		// no capacity) so a single poisoned job can no longer head-of-line block
		// its siblings — the 24-job/66-min freeze. Falls through to FCFS only if
		// nothing in the best model places this tick.
		if bestModel != "" && !full[bestModel] {
			if s.dispatchOneForModel(bestModel) {
				continue
			}
		}

		// FCFS fallback across the remaining (non-full) models.
		job, err := s.store.PickNextJob(full)
		if err != nil {
			slog.Warn("scheduler.pick_next_job error", "error", err)
			continue
		}
		if job == nil {
			s.logIdleSkipIfBacklogged(full)
			continue
		}
		if s.isInFlight(job.ID) {
			s.updateJobState(job.ID, "scheduled", WithStartedAt(nowTS()))
			continue
		}
		if !s.tryDispatchJob(job) {
			s.requeueNoInstance(job)
		}
	}
}

// tryDispatchJob attempts to place and dispatch a single already-picked job:
// mark scheduled, pick an instance (normal chain, then the Fix 3 stale-exclusion
// backstop), reserve the slot + pressure (Fix 5: remote dispatches charge zero),
// and launch the dispatch goroutine. Returns true when dispatched; false when no
// instance could be found (caller applies backoff / model cooldown) or the slot
// was already held (a dispatch race). Extracted from Run so the bounded scan
// (Fix 4) and tests (T6) can drive one placement attempt directly.
func (s *Scheduler) tryDispatchJob(job *Job) bool {
	slog.Info("scheduler.picked_job",
		"job_id", job.ID, "model", job.ModelID, "type", job.JobType, "priority", job.Priority)

	// Mark scheduled so it won't be re-picked. Stamp the dispatch time so a
	// watchdog can recover orphaned scheduled jobs if the dispatch path wedges.
	s.updateJobState(job.ID, "scheduled", WithStartedAt(nowTS()))

	inst, placeReason := s.mgr.PickInstanceForJobWithReason(job, s.config.RemoteAllowedFor(job.ModelID))
	relaxedDispatch := false
	if inst == nil && s.relaxedArmed(job.ID) {
		// Fix 3 backstop: relax STALE exclusions so the job is never permanently
		// unplaceable. Fresh exclusions (active flap) are honoured; relaxed
		// failures use a separate bounded budget and never terminally fail.
		isStale := func(host string) bool { return s.store.ExclusionIsStale(job.ID, host, staleExclusionMinAge) }
		if rInst, rReason := s.mgr.PickInstanceRelaxedForJob(job, s.config.RemoteAllowedFor(job.ModelID), isStale); rInst != nil {
			inst = rInst
			placeReason = rReason
			relaxedDispatch = true
		}
	}
	if inst == nil {
		return false
	}
	inst.setPlacementReason(placeReason)
	s.logger.Log("model.placed", map[string]any{
		"job_id":           job.ID,
		"model_id":         job.ModelID,
		"host":             inst.host,
		"instance_id":      inst.InstanceID,
		"placement_reason": placeReason,
	})
	slog.Info("scheduler.dispatch",
		"job", job.ID, "model", job.ModelID,
		"instance", inst.InstanceID, "instance_state", inst.State(),
		"active_jobs_before", inst.ActiveJobs())

	jobCfg, _ := s.config.GetModel(job.ModelID)
	pressure := *jobCfg.PressureIndex
	if inst.isRemote() {
		pressure = 0 // Fix 5: a dispatch landing on a remote instance contends for zero spark GPU
	}
	if !s.markInFlight(job.ID, inst, pressure, relaxedDispatch) {
		s.updateJobState(job.ID, "scheduled", WithStartedAt(nowTS()))
		return false
	}
	slog.Info("pressure reserved", "model", job.ModelID, "pressure", pressure, "total", s.currentPressure)

	go func(j *Job, inst *Instance, pressure float64) {
		s.dispatchJobToInstance(j, inst, pressure)
		s.Wake()
	}(job, inst, pressure)

	s.tryPreload()
	return true
}

// dispatchOneForModel scans up to placementScanLimit of the model's queued jobs
// in FIFO order and dispatches the first that places, stepping PAST an
// unplaceable job instead of head-of-line blocking every sibling behind it
// (Fix 4). Per-job backoff (placementScanBackoff) keeps an unplaceable job from
// being re-scanned every 100ms tick. Returns true if a job was dispatched. When
// NO candidate places, the oldest is requeued via requeueNoInstance so the
// model cooldown applies as before — but only then, so a placeable sibling is
// never made to wait behind a poisoned one.
func (s *Scheduler) dispatchOneForModel(modelID string) bool {
	candidates, err := s.store.PickQueuedJobsForModel(modelID, placementScanLimit)
	if err != nil {
		slog.Warn("scheduler.scan_for_model error", "model", modelID, "error", err)
		return false
	}
	now := time.Now()
	for _, job := range candidates {
		if s.isInFlight(job.ID) {
			continue // a live dispatch already owns it — skip without backoff
		}
		if s.inPlacementBackoff(job.ID, now) {
			continue // recently failed to place — let it rest one tick
		}
		if s.tryDispatchJob(job) {
			return true // a sibling placed — model healthy, NO model cooldown applied
		}
		// Couldn't place: put it back WITHOUT a model cooldown (a later sibling
		// in this same scan may place) and back off so it isn't rescanned every tick.
		s.updateJobState(job.ID, "queued", WithClearStartedAt())
		s.setPlacementBackoff(job.ID, now)
	}
	if len(candidates) > 0 {
		// Nothing in the window placed this tick — oldest drives the model
		// cooldown so the rest of the fleet keeps flowing while it clears.
		s.requeueNoInstance(candidates[0])
	}
	return false
}

// inPlacementBackoff reports whether a job is resting after a recent placement
// failure (Fix 4), so the bounded scan doesn't retry it every 100ms tick.
func (s *Scheduler) inPlacementBackoff(jobID string, now time.Time) bool {
	s.placementBackoffMu.Lock()
	defer s.placementBackoffMu.Unlock()
	until, ok := s.placementBackoff[jobID]
	return ok && now.Before(until)
}

// setPlacementBackoff records that a job just failed to place and should not be
// re-scanned for placementScanBackoff.
func (s *Scheduler) setPlacementBackoff(jobID string, now time.Time) {
	s.placementBackoffMu.Lock()
	defer s.placementBackoffMu.Unlock()
	s.placementBackoff[jobID] = now.Add(placementScanBackoff)
}

// autoWakeCheckInterval rate-limits the parked-model scan (it queries the
// store per model) so the 100ms tick doesn't hammer SQLite.
// Var for the same test-cadence reason as placementScanBackoff; production
// default unchanged.
var autoWakeCheckInterval = 5 * time.Second

// defaultAutoWakeGrace is how long a parked model may hold queued work before
// the guard scales it back up, when config.auto_wake_seconds is unset.
const defaultAutoWakeGrace = 300 * time.Second

// autoWakeParkedModels scales any model that has had queued work but
// max_instances=0 for longer than the grace period back to 1 instance, and
// persists the change. This is the safety net for the "parked and forgotten"
// outage: scale-to-zero is a legitimate temporary operation (free VRAM for a
// big one-off job), but nothing used to force it back, so a crashed or
// forgetful orchestrator left the model accepting jobs it could never run.
// Demand-driven: a parked model with an empty queue stays parked. Waking only
// creates a stopped instance slot — actual model load remains subject to the
// scheduler's normal VRAM fitting, so this can never overcommit memory.
func (s *Scheduler) autoWakeParkedModels() {
	if s.config.AutoWakeSeconds < 0 {
		return
	}
	grace := defaultAutoWakeGrace
	if s.config.AutoWakeSeconds > 0 {
		grace = time.Duration(s.config.AutoWakeSeconds) * time.Second
	}

	s.autoWakeMu.Lock()
	defer s.autoWakeMu.Unlock()
	now := time.Now()
	if now.Sub(s.lastAutoWakeCheck) < autoWakeCheckInterval {
		return
	}
	s.lastAutoWakeCheck = now

	pending := s.pendingJobsByModel()

	// Forget models that gained instances or drained their queue.
	for id := range s.starvedSince {
		cfg, ok := s.config.GetModel(id)
		if !ok || pending[id] == 0 || cfg.MaxInstances == nil || *cfg.MaxInstances != 0 {
			delete(s.starvedSince, id)
		}
	}

	for id, n := range pending {
		if n == 0 {
			continue
		}
		cfg, ok := s.config.GetModel(id)
		if !ok || cfg.MaxInstances == nil || *cfg.MaxInstances != 0 {
			continue
		}
		if disabledStillImageConfig(id, cfg) {
			slog.Error("security policy: auto-wake refused for disabled still-image model",
				"model", id, "policy", stillImageDisabledMessage)
			delete(s.starvedSince, id)
			continue
		}
		first, seen := s.starvedSince[id]
		if !seen {
			s.starvedSince[id] = now
			slog.Warn("scheduler.parked_model_has_backlog",
				"model", id, "queued", n, "auto_wake_in", grace.String())
			continue
		}
		if now.Sub(first) < grace {
			continue
		}

		current := cfg
		one := 1
		cfg.MaxInstances = &one
		var scaleResult map[string]any
		err := persistModelConfigTransaction(s.mgr.projectRoot, id, cfg, s.config.VRAMBudgetGB, func() error {
			s.config.SetModel(id, cfg)
			scaleResult = s.mgr.ScaleModel(id, 1, cfg)
			s.mgr.ApplyModelConfig(id, cfg)
			return verifyModelRuntime(s.config, s.mgr, id, cfg, 1)
		}, func() error {
			s.config.SetModel(id, current)
			s.mgr.ScaleModel(id, 0, current)
			s.mgr.ApplyModelConfig(id, current)
			return verifyModelRuntime(s.config, s.mgr, id, current, 0)
		})
		if err != nil {
			slog.Error("scheduler.auto_wake transaction failed", "model", id, "error", err)
			continue
		}
		s.rescoreModel(id)
		s.logger.Log("model.auto_wake", map[string]any{
			"model_id":        id,
			"queued_jobs":     n,
			"starved_seconds": now.Sub(first).Seconds(),
			"added":           scaleResult["added"],
		})
		slog.Warn("scheduler.auto_wake: parked model had backlog past grace — scaled back to 1",
			"model", id, "queued", n, "starved", now.Sub(first).String())
		delete(s.starvedSince, id)
	}
}

// logIdleSkipIfBacklogged emits a diagnostic when the scheduler ticks,
// PickNextJob returns nil, but there is queued work for at least one model.
// That combination means every model with backlog was filtered out (paused,
// at capacity, or over the pressure budget) — historically silent, which
// made "queue not draining" impossible to diagnose from the log alone.
// Rate-limited to once per 5s so the 100ms tick doesn't flood the log.
func (s *Scheduler) logIdleSkipIfBacklogged(full map[string]bool) {
	pending := s.pendingJobsByModel()
	totalPending := 0
	for _, n := range pending {
		totalPending += n
	}
	if totalPending == 0 {
		return
	}

	s.lastIdleLogMu.Lock()
	if time.Since(s.lastIdleLog) < 5*time.Second {
		s.lastIdleLogMu.Unlock()
		return
	}
	s.lastIdleLog = time.Now()
	s.lastIdleLogMu.Unlock()

	s.pressureMu.Lock()
	cp := s.currentPressure
	s.pressureMu.Unlock()

	fullList := make([]string, 0, len(full))
	for m := range full {
		fullList = append(fullList, m)
	}
	pendingFull := make(map[string]int)
	for m, n := range pending {
		if n > 0 && full[m] {
			pendingFull[m] = n
		}
	}
	slog.Info("scheduler.idle_skip: backlog present but no job dispatched",
		"total_pending", totalPending,
		"pending_by_model", pending,
		"full_models", fullList,
		"pending_in_full_models", pendingFull,
		"current_pressure", cp)
}

// RunScheduledWatchdog requeues jobs stuck in "scheduled" long enough that
// they are almost certainly orphaned from a dead or wedged dispatch path.
func (s *Scheduler) RunScheduledWatchdog(ctx context.Context) {
	const (
		interval = 5 * time.Second
		staleSec = 15.0
	)

	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}

		recovered := s.requeueStuckScheduled(staleSec)
		if recovered > 0 {
			slog.Warn("scheduled watchdog: requeued orphaned scheduled jobs", "count", recovered)
			s.Wake()
		}
	}
}

func (s *Scheduler) requeueStuckScheduled(staleSec float64) int {
	stuck, err := s.store.ListStuckScheduled(staleSec)
	if err != nil {
		slog.Warn("scheduled watchdog: failed to list stuck jobs", "error", err)
		return 0
	}
	recovered := 0
	for _, jobID := range stuck {
		// A slow model load legitimately keeps a job scheduled. Only dispatches
		// with no live owner, such as jobs orphaned by a restart, are requeued.
		if s.isInFlight(jobID) {
			continue
		}
		if err := s.store.UpdateState(jobID, "queued", WithClearStartedAt()); err != nil {
			slog.Warn("scheduled watchdog: requeue failed", "job", jobID, "error", err)
			continue
		}
		recovered++
	}
	return recovered
}

// RunInFlightReconciler keeps the in-memory reservation accounting (instance
// activeJobs + currentPressure, surfaced by /v1/ps) consistent with the store
// (/v1/jobs). It is the safety net for the class of bug where the two views
// silently diverge: if a job is still in the in-flight registry but the store
// says it reached a terminal state, the dispatch goroutine stranded (e.g.
// blocked in InferRaw after a duplicate response consumed its channel) and
// will never run its defer. Left alone, that leaked activeJobs pins the model
// loaded forever and the leaked pressure starves real work. Here we detect it,
// release the reservation idempotently, and log the divergence.
func (s *Scheduler) RunInFlightReconciler(ctx context.Context) {
	ticker := time.NewTicker(30 * time.Second)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}
		s.reconcileInFlight()
	}
}

// reconcileInFlight is one pass of the reconciler: for every job still holding
// an in-flight reservation, if the store says it already reached a terminal
// state the dispatch goroutine stranded — release the leaked reservation
// idempotently and log the divergence. Returns the number of jobs healed.
func (s *Scheduler) reconcileInFlight() int {
	healed := 0
	for _, jobID := range s.inFlightIDs() {
		job, err := s.store.GetJob(jobID)
		if err != nil || job == nil {
			continue
		}
		switch job.State {
		case "completed", "failed", "cancelled":
			inst, ok := s.releaseInFlightOwned(jobID, true)
			if !ok {
				continue // already released, or exact native owner still retains physical authority
			}
			slog.Warn("reconciler: healed stranded in-flight job — reservation leaked",
				"job", jobID, "model", job.ModelID, "store_state", job.State,
				"instance", inst.InstanceID)
			s.logger.Log("scheduler.inflight_reconciled", map[string]any{
				"job_id":      jobID,
				"model_id":    job.ModelID,
				"store_state": job.State,
				"instance_id": inst.InstanceID,
			})
			s.mgr.ReleaseAndCheck(inst)
			s.rescoreModel(job.ModelID)
			healed++
		}
	}
	return healed
}

// RunKeepalive evicts idle models past their keep_alive_seconds.
//
// Safety rules (learned the hard way):
//   - NEVER evict a model that has queued or scheduled work. Idle time while
//     jobs are waiting is not "really" idle — it just means the scheduler is
//     paused for some reason (cooldown, in-flight dispatch, etc.).
//   - NEVER evict a model whose inference or load circuit-breaker is active.
//     Cooldown time is artificial idleness; evicting forces a cold reload
//     (minutes) the instant the cooldown expires.
//   - NEVER evict while active > 0 (existing rule).
func (s *Scheduler) RunKeepalive(ctx context.Context) {
	ticker := time.NewTicker(10 * time.Second)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}

		now := time.Now()
		for modelID, cfg := range s.config.CloneModels() {
			// Skip if a circuit-breaker is currently holding dispatch back —
			// the model only looks idle because we stopped feeding it.
			if paused, until := s.IsModelPaused(modelID); paused {
				slog.Debug("keepalive skip: inference cooldown active",
					"model", modelID, "resume_at", until.Format(time.RFC3339))
				continue
			}
			if paused, until := s.IsModelLoadPaused(modelID); paused {
				slog.Debug("keepalive skip: load cooldown active",
					"model", modelID, "resume_at", until.Format(time.RFC3339))
				continue
			}

			// Skip if there is pending work queued for this model — evicting
			// now would force an expensive cold reload for jobs we already have.
			pending := 0
			if counts, err := s.store.CountByState(modelID); err == nil {
				pending = counts["queued"] + counts["scheduled"] + counts["running"]
			}
			if pending > 0 {
				slog.Debug("keepalive skip: pending work",
					"model", modelID, "pending_jobs", pending)
				continue
			}

			for _, inst := range s.mgr.GetModelInstances(modelID) {
				st := inst.State()
				active := inst.ActiveJobs()
				if active > 0 {
					continue // NEVER unload while active
				}
				if st == "loading" || st == "unloading" {
					continue // NEVER touch loading/unloading instances
				}
				if st != "loaded" || inst.residencyProtected() {
					continue
				}
				la := inst.LastActive()
				if la.IsZero() {
					continue
				}
				if now.Sub(la) > time.Duration(cfg.KeepAliveSec)*time.Second {
					idle := now.Sub(la).Seconds()
					slog.Info("keepalive evicting", "instance", inst.InstanceID,
						"idle_seconds", idle, "keep_alive_seconds", cfg.KeepAliveSec)
					if err := inst.Unload(); err != nil {
						slog.Error("keepalive unload failed", "instance", inst.InstanceID, "error", err)
						continue
					}
					s.logger.Log("model.evict_done", map[string]any{
						"model_id":    inst.ModelID,
						"instance_id": inst.InstanceID,
						"reason":      "keepalive_expired",
					})
					s.rescoreModel(modelID)
				}
			}
		}
	}
}

// RunJobWatchdog periodically checks for jobs stuck in "running" state past their
// model's max_runtime_seconds and marks them as failed.
func (s *Scheduler) RunJobWatchdog(ctx context.Context) {
	ticker := time.NewTicker(30 * time.Second)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}

		jobs, err := s.store.GetRunningJobs()
		if err != nil {
			slog.Warn("watchdog: failed to query running jobs", "error", err)
			continue
		}

		now := nowTS()
		for _, job := range jobs {
			if job.StartedAt == nil {
				continue
			}

			cfg, ok := s.config.GetModel(job.ModelID)
			if !ok {
				continue
			}

			maxSec := float64(cfg.MaxRuntimeSec)
			elapsed := now - *job.StartedAt
			if maxSec == 0 || elapsed < maxSec {
				continue
			}

			errMsg := fmt.Sprintf("job timed out after %ds (limit %ds)", int(elapsed), cfg.MaxRuntimeSec)
			slog.Warn("watchdog: timing out stuck job",
				"job_id", job.ID,
				"model_id", job.ModelID,
				"elapsed_seconds", int(elapsed),
				"max_runtime_seconds", cfg.MaxRuntimeSec,
			)
			s.updateJobState(job.ID, "failed", WithError(errMsg), WithFinishedAt(now))
			s.logger.Log("job.timeout", map[string]any{
				"job_id":              job.ID,
				"model_id":            job.ModelID,
				"elapsed_seconds":     int(elapsed),
				"max_runtime_seconds": cfg.MaxRuntimeSec,
			})
			if n := s.store.ResolveFollowers(job.ID, "failed", nil, errMsg, s.outputDir); n > 0 {
				slog.Info("watchdog: resolved follower jobs", "original", job.ID, "followers", n)
			}
			s.cleanupJobInbox(job)
		}
	}
}

// RunModelHealthWatchdog periodically checks for models in broken states
// and resets them so the next job attempt starts fresh.
func (s *Scheduler) RunModelHealthWatchdog(ctx context.Context) {
	ticker := time.NewTicker(30 * time.Second)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}

		for modelID, modelCfg := range s.config.CloneModels() {
			for _, inst := range s.mgr.GetModelInstances(modelID) {
				witness := inst.workerWitness()
				state := witness.state

				// Check 1: Instance in "error" state with no active jobs — kill and
				// reset to stopped so next ensureLoaded starts fresh.
				if state == "error" && inst.ActiveJobs() == 0 {
					slog.Warn("health watchdog: resetting errored instance",
						"instance", inst.InstanceID, "model", modelID)
					if !inst.killObserved(witness, safetyHealthError, nil, func() bool { return inst.state == "error" && inst.ActiveJobs() == 0 && !inst.loadInFlight.Load() }) {
						continue
					}
					s.logger.Log("model.health_reset", map[string]any{
						"model_id":    modelID,
						"instance_id": inst.InstanceID,
						"reason":      "error_state_reset",
					})
				}

				// Check 2: Instance stuck in "loading" for too long.
				// Allowance is the maximum of:
				//   • 3× the configured load_ms (so calibrated estimates win
				//     when they're high — e.g. ltx2-denoise1 at 420s)
				//   • size-based estimate: 60s framework overhead + 8s per GB
				//     of declared memory_gb. Covers reading weights from disk
				//     (~250 MB/s shared FS), framework init, and GPU upload.
				//
				// Examples with the size formula:
				//   1 GB  →  68 s    (small adapter)
				//   17 GB → 196 s   (moondream)
				//   23 GB → 244 s   (z-image-turbo)
				//   40 GB → 380 s   (gemma 26B with 0.32 util)
				//   80 GB → 700 s   (gemma 26B with 0.85 util)
				//
				// The previous 60-second floor was way too aggressive for any
				// non-trivial model — vLLM cold-start of a 13 GB checkpoint
				// alone takes ~30s before it even starts allocating KV cache.
				// Killing during legitimate loading caused the moondream
				// double-spawn cascade described in 2af5feb.
				//
				// The instance's lastActive is reset when state transitions to
				// "loading", so this measures from the start of THIS load
				// attempt only.
				if state == "loading" {
					maxLoadSec := modelCfg.LoadMs / 1000.0 * 3
					sizeBased := 60.0 + modelCfg.MemoryGB*8.0
					if sizeBased > maxLoadSec {
						maxLoadSec = sizeBased
					}
					la := witness.lastActive
					if !la.IsZero() && time.Since(la).Seconds() > maxLoadSec {
						slog.Warn("health watchdog: loading stuck, killing instance",
							"instance", inst.InstanceID, "model", modelID,
							"loading_seconds", time.Since(la).Seconds(),
							"max_load_sec", maxLoadSec,
							"memory_gb", modelCfg.MemoryGB)
						if !inst.killObserved(witness, safetyHealthLoading, nil, func() bool {
							return inst.state == "loading" && inst.lastActive.Equal(la) && time.Since(inst.lastActive).Seconds() > maxLoadSec
						}) {
							continue
						}
						s.logger.Log("model.health_reset", map[string]any{
							"model_id":     modelID,
							"instance_id":  inst.InstanceID,
							"reason":       "loading_stuck",
							"max_load_sec": maxLoadSec,
						})
					}
				}
			}
		}

		// Periodically reconcile following jobs whose originals are stuck
		if n := s.store.ReconcileFollowingJobs(s.outputDir); n > 0 {
			slog.Info("health watchdog: reconciled following jobs", "count", n)
		}
	}
}

// RunVRAMWatchdog periodically checks effective VRAM usage and proactively
// evicts idle models when memory pressure is too high, preventing OOM crashes.
func (s *Scheduler) RunVRAMWatchdog(ctx context.Context) {
	const (
		interval   = 15 * time.Second
		headroomGB = 2.0 // evict when effective usage is within 2GB of budget
	)

	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}

		// Reclaim leaked bookkeeping from dead instances every tick. This is
		// the safety net that prevents the failure mode where workers crash
		// without releasing their reservation and the budget appears full
		// forever (queue stalls, 15min circuit-breaker repeats).
		if leaked := s.mgr.ReconcileFromInstances(); leaked > 0 {
			s.logger.Log("vram.reconciled_orphan", map[string]any{
				"freed_gb": leaked,
			})
			s.Wake()
		}

		effective, actual, allocated, reserved := s.mgr.EffectiveUsedGB()
		budget := s.mgr.BudgetGB()
		overage := effective - (budget - headroomGB)

		if overage <= 0 {
			// Reconcile bookkeeping drift even when not under pressure
			s.mgr.ReconcileUsedGB(actual, 1.0)
			continue
		}

		slog.Warn("vram watchdog: memory pressure detected",
			"effective_gb", effective,
			"actual_gb", actual,
			"allocated_gb", allocated,
			"reserved_gb", reserved,
			"budget_gb", budget,
			"overage_gb", overage,
		)
		s.logger.Log("vram.pressure", map[string]any{
			"effective_gb": effective,
			"actual_gb":    actual,
			"allocated_gb": allocated,
			"reserved_gb":  reserved,
			"budget_gb":    budget,
			"overage_gb":   overage,
		})

		// Reconcile bookkeeping before eviction
		s.mgr.ReconcileUsedGB(actual, 1.0)

		// Build queue counts for eviction priority. Include running jobs so
		// that a model actively working through a batch is still counted as
		// "has queued work" between individual job completions — otherwise a
		// model can momentarily show queued=0 (right as one job finishes and
		// the next is picked) and be evicted in favour of a model with zero
		// pending work.
		queuedJobs := make(map[string]int)
		for _, modelID := range s.config.ModelIDs() {
			counts, err := s.store.CountByState(modelID)
			if err != nil {
				continue
			}
			queuedJobs[modelID] = counts["queued"] + counts["scheduled"] + counts["running"]
		}

		// nil allowQueued: memory-pressure relief must always be able to evict —
		// the swap-patience guard only applies to model-for-model swaps.
		freed, err := s.mgr.EvictForGBWithQueueInfo(overage, queuedJobs, nil)
		// The ordinary 2GB headroom policy is not a safety override. Only
		// measured actual usage still above the hard budget, after routine
		// relief, permits breaking a residency lock.
		if err != nil && actual > budget {
			if hardOverage := s.mgr.ActualVRAMGB() - budget; hardOverage > 0 {
				hardFreed, hardErr := s.mgr.evictForGBWithQueueInfo(hardOverage, queuedJobs, nil, true)
				freed += hardFreed
				err = hardErr
			}
		}
		if err != nil {
			slog.Warn("vram watchdog: could not free enough memory",
				"needed_gb", overage, "freed_gb", freed, "error", err)
		} else {
			slog.Info("vram watchdog: eviction complete",
				"freed_gb", freed, "needed_gb", overage)
		}
		s.logger.Log("vram.eviction", map[string]any{
			"freed_gb":  freed,
			"needed_gb": overage,
			"success":   err == nil,
		})

		s.rescoreAll()
	}
}

// cleanupJobInbox is a no-op kept for call-site compatibility.
//
// It used to delete this job's inbox inputs the instant the job reached a
// terminal state, after checking only "is any *currently active* job still
// referencing this file?". That race deletes inputs out from under
// multi-stage clients that batch their submissions: e.g. ltx2 stages a
// boundary jpg, submits encode, encode completes, cleanup deletes the jpg,
// THEN ltx2 submits denoise1 referencing that jpg → "No such file".
//
// Inbox cleanup is now done exclusively by CleanupOrphanedInboxFiles
// (orphan sweep) which only deletes files that have no active references
// AND are older than inboxOrphanMinAge. That gives every file a grace
// period in which a follow-up job can reference it before it's eligible
// for deletion.
func (s *Scheduler) cleanupJobInbox(job *Job) {
	_ = job
}

// inboxOrphanMinAge is how old an inbox file must be before the orphan
// sweep is allowed to delete it. Sized to cover the worst-case pipeline
// latency under heavy queue contention — e.g. an ltx2 music_video that
// stages boundary jpgs, then submits encode → defect-check (gemma) →
// denoise1 → denoise2 in serial waves. With shared GPU contention from
// other workloads (tts queues etc.) the gap between first submission
// and last reference can exceed a day. Seven days matches arbiter-client's
// maximum lease and prevents the orphan fallback from undercutting that
// contract while retaining a finite cleanup bound.
const inboxOrphanMinAge = 7 * 24 * time.Hour

// ValidateJobInputs returns a detailed error if any file path declared in
// the payload can't be opened. Checks every absolute path under known
// share-mount prefixes — both inbox/ (originally-staged inputs) AND
// output/ (outputs of previous pipeline stages, e.g. ltx2-encode →
// ltx2-denoise1 reading encoded.pt). Each path is os.Stat'd and the
// specific failure (missing / broken symlink / permission / I/O) is
// surfaced verbatim so the caller knows exactly what's wrong.
//
// Called at job-submission time so a job with bad paths is rejected with
// HTTP 400 BEFORE entering the queue — no model load, no dispatch, no
// circuit-breaker risk. Also called by the inbox watchdog as a safety
// net for paths that disappear after submission.
func (s *Scheduler) ValidateJobInputs(payload json.RawMessage) error {
	prefixes := s.checkablePathPrefixes()
	if len(prefixes) == 0 {
		return nil
	}
	paths := extractCheckablePaths(payload, prefixes)
	if len(paths) == 0 {
		return nil
	}
	var failures []string
	for _, p := range paths {
		// Reject definitively-bad inputs up front, at SUBMISSION — never queue
		// a job (let alone load a model) for a file that can never be valid
		// media. A macOS AppleDouble resource fork (._*) is junk by name; a
		// 0-byte file has no content. Fail instantly with a client-error
		// message (see isClientError) so the model's circuit breaker is spared.
		if strings.HasPrefix(filepath.Base(p), "._") {
			failures = append(failures, fmt.Sprintf("%s: bad input file (macOS resource fork '._', not real media)", p))
			continue
		}
		info, err := os.Stat(p)
		if err != nil {
			// Build a precise reason. os.Stat returns *PathError whose
			// inner err encodes the syscall errno (ENOENT, EINVAL, etc.).
			// Surface the underlying error string verbatim so the caller
			// sees e.g. "no such file or directory" vs "invalid argument
			// (broken symlink on CIFS — target was deleted)".
			reason := classifyStatError(p, err)
			failures = append(failures, fmt.Sprintf("%s: %s", p, reason))
			continue
		}
		if info.Size() == 0 {
			failures = append(failures, fmt.Sprintf("%s: bad input file (empty, 0 bytes)", p))
		}
	}
	if len(failures) > 0 {
		return fmt.Errorf("job rejected: %d input path(s) unreadable:\n  %s",
			len(failures), strings.Join(failures, "\n  "))
	}
	return nil
}

// checkablePathPrefixes returns the absolute path prefixes the validator
// will scan for. Currently the share mount root (covers inbox/ and
// output/) and the local output directory (for non-share deployments).
func (s *Scheduler) checkablePathPrefixes() []string {
	var out []string
	if s.config != nil && s.config.ShareMount != "" {
		out = append(out, strings.TrimRight(s.config.ShareMount, "/")+"/")
	}
	if s.outputDir != "" {
		clean := strings.TrimRight(s.outputDir, "/") + "/"
		// Avoid a duplicate when outputDir is under ShareMount.
		dup := false
		for _, p := range out {
			if strings.HasPrefix(clean, p) {
				dup = true
				break
			}
		}
		if !dup {
			out = append(out, clean)
		}
	}
	return out
}

// extractCheckablePaths walks the payload for any string starting with one
// of the supplied absolute prefixes.
func extractCheckablePaths(payload json.RawMessage, prefixes []string) []string {
	var v any
	if err := json.Unmarshal(payload, &v); err != nil {
		return nil
	}
	var out []string
	walkJSONMulti(v, prefixes, &out)
	return out
}

func walkJSONMulti(v any, prefixes []string, out *[]string) {
	switch t := v.(type) {
	case string:
		for _, p := range prefixes {
			if strings.HasPrefix(t, p) {
				*out = append(*out, t)
				return
			}
		}
	case map[string]any:
		for _, val := range t {
			walkJSONMulti(val, prefixes, out)
		}
	case []any:
		for _, val := range t {
			walkJSONMulti(val, prefixes, out)
		}
	}
}

// classifyStatError turns a stat() error into a human-readable reason
// that explains what's actually wrong, not just "stat failed".
func classifyStatError(path string, err error) string {
	if os.IsNotExist(err) {
		return "no such file or directory"
	}
	if os.IsPermission(err) {
		return "permission denied"
	}
	low := strings.ToLower(err.Error())
	switch {
	case strings.Contains(low, "invalid argument"):
		// On CIFS with symlink=native, EINVAL is what you get for a
		// symlink whose target was deleted. Spell that out — the caller
		// almost certainly cares (this is the dedup-symlink lifecycle bug).
		if lst, lerr := os.Lstat(path); lerr == nil && lst.Mode()&os.ModeSymlink != 0 {
			tgt, _ := os.Readlink(path)
			return fmt.Sprintf("invalid argument — broken symlink → %q (target gone or unreachable on this mount)", tgt)
		}
		return "invalid argument (likely broken symlink or unmounted path)"
	case strings.Contains(low, "stale file handle"):
		return "stale NFS/CIFS file handle (mount needs refresh)"
	case strings.Contains(low, "i/o error"):
		return "I/O error (storage / mount problem)"
	}
	return err.Error()
}

// isClientError returns true when an inference error string indicates a
// fatal client-side problem (bad input, missing/unreadable file, broken
// dependency from a previous pipeline stage) rather than a model fault.
// These should NOT count toward the inference circuit breaker — the model
// is fine, the caller submitted bad data. Penalising the model would pause
// it for 15 minutes and starve every other queued job.
//
// Watched errno values:
//
//	2  ENOENT  — no such file or directory
//	5  EIO     — I/O error (often stale NFS/CIFS handle)
//	13 EACCES  — permission denied
//	22 EINVAL  — invalid argument (broken symlink on CIFS, bad path syntax)
//	116 ESTALE — stale file handle (NFS specific)
//
// All of these mean "the bytes the worker wanted to read aren't reachable"
// — never a model bug, always upstream of the worker.
func isClientError(s string) bool {
	low := strings.ToLower(s)
	switch {
	case strings.Contains(low, "no such file or directory"),
		strings.Contains(low, "filenotfounderror"),
		strings.Contains(low, "input file(s) missing"),
		strings.Contains(low, "stale file handle"),
		strings.Contains(low, "permission denied"),
		strings.Contains(low, "i/o error"),
		// bad/unparseable input media — the file is reachable but garbage:
		// resource forks, empty files, corrupt/unsupported images. Failed
		// instantly upfront by base.py; never a model fault.
		strings.Contains(low, "bad input file"),
		strings.Contains(low, "bad input image"),
		strings.Contains(low, "resource fork"),
		strings.Contains(low, "cannot identify image file"),
		strings.Contains(low, "unidentifiedimageerror"),
		strings.Contains(low, "cannot decode"),
		strings.Contains(low, "no faces detected"),
		strings.Contains(low, "invalid argument") && strings.Contains(low, "/mnt/") ||
			strings.Contains(low, "invalid argument") && strings.Contains(low, "/output/"),
		strings.Contains(low, "[errno 2]"),
		strings.Contains(low, "[errno 5]"),
		strings.Contains(low, "[errno 13]"),
		strings.Contains(low, "[errno 22]"),
		strings.Contains(low, "[errno 116]"):
		return true
	}
	return false
}

// RunInboxWatchdog periodically cleans orphaned inbox files AND fails any
// queued jobs whose declared inputs have disappeared. The two operations
// share the same active-job snapshot, and failing missing-input jobs here
// (rather than at dispatch) prevents 10 such jobs from cascading into a
// 15-minute inference circuit-breaker trip.
//
// Cadence: every 60 seconds. Cheap when the queue is small.
func (s *Scheduler) RunInboxWatchdog(ctx context.Context) {
	if s.inboxDir == "" {
		return
	}
	t := time.NewTicker(60 * time.Second)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			if _, err := s.CleanupOrphanedInboxFiles(); err != nil {
				slog.Warn("inbox watchdog: cleanup failed", "error", err)
			}
		}
	}
}

// CleanupOrphanedInboxFiles removes files from the inbox that are not
// referenced by any queued, scheduled, running, or following job AND are
// older than inboxOrphanMinAge. After deletion runs, also fail any queued
// jobs whose declared input files no longer exist — that prevents the
// worker from cascading 10 "file not found" errors and tripping the
// inference circuit breaker.
func (s *Scheduler) CleanupOrphanedInboxFiles() (int, error) {
	if s.inboxDir == "" {
		return 0, nil
	}

	// Collect all inbox paths referenced by active jobs.
	activeJobs, err := s.store.GetActiveJobs()
	if err != nil {
		return 0, fmt.Errorf("get active jobs: %w", err)
	}
	referenced := make(map[string]bool)
	for _, j := range activeJobs {
		for _, f := range extractInboxPaths(j.Payload, s.inboxDir) {
			referenced[f] = true
		}
	}

	entries, err := os.ReadDir(s.inboxDir)
	if err != nil {
		return 0, fmt.Errorf("read inbox dir: %w", err)
	}

	deleted := 0
	cutoff := time.Now().Add(-inboxOrphanMinAge)
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		path := filepath.Join(s.inboxDir, e.Name())
		if referenced[path] {
			continue
		}
		info, err := e.Info()
		if err != nil {
			continue
		}
		if info.ModTime().After(cutoff) {
			// Too young — give multi-stage clients a chance to register
			// follow-up jobs that reference this file.
			continue
		}
		if err := os.Remove(path); err != nil && !os.IsNotExist(err) {
			slog.Warn("inbox cleanup: failed to remove orphan", "file", path, "error", err)
		} else if err == nil {
			deleted++
		}
	}

	// Inverse sweep: any queued job whose declared inputs are now missing
	// will fail the moment it dispatches. Better to fail it here with a
	// clear error than let 10 such jobs trip the circuit breaker. Always
	// runs (even when nothing was deleted this cycle) — files can also
	// disappear due to external causes (mount blip, manual cleanup).
	failed := s.failQueuedJobsWithMissingInputs(activeJobs)
	if failed > 0 {
		slog.Warn("inbox cleanup: failed queued jobs with missing inputs", "count", failed)
	}
	return deleted, nil
}

// failQueuedJobsWithMissingInputs scans the supplied (active) jobs and marks
// any in state "queued" as failed if any declared input file is unreadable.
// Uses the same ValidateJobInputs check as job submission, so the inverse
// sweep catches paths that were valid at submission but disappeared since
// (e.g. a previous pipeline stage's output dir cleaned up, mount blip, etc).
// Returns the number of jobs failed. Caller passes the list to avoid a
// redundant store query.
func (s *Scheduler) failQueuedJobsWithMissingInputs(active []*Job) int {
	if len(s.checkablePathPrefixes()) == 0 {
		return 0
	}
	failed := 0
	for _, j := range active {
		if j.State != "queued" {
			continue
		}
		err := s.ValidateJobInputs(j.Payload)
		if err == nil {
			continue
		}
		errMsg := err.Error()
		s.updateJobState(j.ID, "failed",
			WithError(errMsg), WithFinishedAt(nowTS()))
		s.logger.Log("job.failed", map[string]any{
			"job_id":   j.ID,
			"model_id": j.ModelID,
			"reason":   "unreachable_inputs",
			"detail":   errMsg,
		})
		slog.Warn("failing queued job — input(s) unreachable",
			"job", j.ID, "model", j.ModelID, "error", errMsg)
		failed++
	}
	return failed
}

// extractInboxPaths walks a JSON payload and returns every string value that
// starts with inboxDir.
func extractInboxPaths(payload json.RawMessage, inboxDir string) []string {
	var v any
	if err := json.Unmarshal(payload, &v); err != nil {
		return nil
	}
	prefix := inboxDir + "/"
	var out []string
	walkJSON(v, prefix, &out)
	return out
}

func walkJSON(v any, prefix string, out *[]string) {
	switch t := v.(type) {
	case string:
		if strings.HasPrefix(t, prefix) {
			*out = append(*out, t)
		}
	case map[string]any:
		for _, val := range t {
			walkJSON(val, prefix, out)
		}
	case []any:
		for _, val := range t {
			walkJSON(val, prefix, out)
		}
	}
}
