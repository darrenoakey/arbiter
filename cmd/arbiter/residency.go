package main

import (
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"time"
)

var errResidencyLocked = errors.New("model residency locked; explicitly unlock first")

// Process-local intent for exactly one existing local GPU worker. It is not a
// reservation, fake job, or claim of memory surviving process/daemon death.
type ResidencyStatus struct {
	ModelID    string     `json:"model_id"`
	InstanceID string     `json:"instance_id,omitempty"`
	Locked     bool       `json:"locked"`
	Resident   bool       `json:"resident"`
	LockedAt   *time.Time `json:"locked_at,omitempty"`
	LostReason string     `json:"lost_reason,omitempty"`
}

func (inst *Instance) residencyProtectedLocked() bool {
	return !inst.residencyLockedAt.IsZero() && inst.residencyLostReason == ""
}
func (inst *Instance) residencyProtected() bool {
	inst.mu.Lock()
	defer inst.mu.Unlock()
	return inst.residencyProtectedLocked()
}
func (inst *Instance) loseResidencyLocked(reason string) {
	if !inst.residencyProtectedLocked() {
		return
	}
	inst.residencyLostReason = reason
	slog.Warn("locked model residency lost", "model", inst.ModelID, "instance", inst.InstanceID, "reason", reason)
}
func (inst *Instance) residencyStatus() ResidencyStatus {
	inst.mu.Lock()
	defer inst.mu.Unlock()
	at := inst.residencyLockedAt
	status := ResidencyStatus{ModelID: inst.ModelID, InstanceID: inst.InstanceID, Locked: !at.IsZero(),
		Resident:   inst.residencyProtectedLocked() && inst.state == "loaded" && inst.vramHeld,
		LostReason: inst.residencyLostReason}
	if status.Locked {
		status.LockedAt = &at
	}
	return status
}

func (m *InstanceManager) ResidencyStatus(modelID string) ResidencyStatus {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.residencyStatusLocked(modelID)
}
func (m *InstanceManager) residencyStatusLocked(modelID string) ResidencyStatus {
	if inst := m.residencyLocks[modelID]; inst != nil {
		return inst.residencyStatus()
	}
	return ResidencyStatus{ModelID: modelID}
}

// Serialize against pool-changing operations, then against the exact
// worker's unload transition. A lock cannot succeed on a stale selection.
func (m *InstanceManager) LockResidentModel(modelID string) (ResidencyStatus, error) {
	m.residencyLifecycleMu.Lock()
	defer m.residencyLifecycleMu.Unlock()
	m.mu.Lock()
	defer m.mu.Unlock()
	if current := m.residencyLocks[modelID]; current != nil {
		status := current.residencyStatus()
		if status.Resident {
			return status, nil
		}
		return status, fmt.Errorf("residency was lost (%s); unlock before locking another resident worker", status.LostReason)
	}
	for _, id := range m.byModel[modelID] {
		inst := m.instances[id]
		if inst == nil || inst.isRemote() || m.condemned[id] {
			continue
		}
		inst.mu.Lock()
		if inst.state != "loaded" || !inst.vramHeld || inst.loadInFlight.Load() || inst.cmd == nil || inst.cmd.Process == nil {
			inst.mu.Unlock()
			continue
		}
		inst.residencyLockedAt = time.Now()
		inst.residencyLostReason = ""
		inst.mu.Unlock()
		if m.residencyLocks == nil {
			m.residencyLocks = make(map[string]*Instance)
		}
		m.residencyLocks[modelID] = inst
		// A parked claim for an impossible model must not withhold the
		// genuine remaining capacity from smaller jobs.
		if c := m.starvationClaim; c.modelID != "" && c.gb > m.budgetGB-m.reservedGB-m.lockedResidentGBLocked()+1e-9 {
			m.starvationClaim = starvationClaim{}
		}
		status := inst.residencyStatus()
		slog.Info("model residency locked", "model", modelID, "instance", id)
		if !status.Resident {
			return status, fmt.Errorf("worker lost residency during lock")
		}
		return status, nil
	}
	return ResidencyStatus{ModelID: modelID}, fmt.Errorf("no loaded local GPU worker for %s; preload first and retry", modelID)
}
func (m *InstanceManager) UnlockResidentModel(modelID string) ResidencyStatus {
	m.residencyLifecycleMu.Lock()
	defer m.residencyLifecycleMu.Unlock()
	m.mu.Lock()
	defer m.mu.Unlock()
	if inst := m.residencyLocks[modelID]; inst != nil {
		inst.mu.Lock()
		inst.residencyLockedAt = time.Time{}
		inst.residencyLostReason = ""
		inst.mu.Unlock()
		delete(m.residencyLocks, modelID)
		slog.Info("model residency unlocked", "model", modelID, "instance", inst.InstanceID)
	}
	return ResidencyStatus{ModelID: modelID}
}
func (m *InstanceManager) lockedResidentGBLocked() float64 {
	var gb float64
	for _, inst := range m.residencyLocks {
		inst.mu.Lock()
		if inst.residencyProtectedLocked() && inst.vramHeld {
			gb += inst.memoryGB
		}
		inst.mu.Unlock()
	}
	return gb
}
func (m *InstanceManager) hasResidencyLock(modelID string) bool {
	return m.ResidencyStatus(modelID).Locked
}
func (m *InstanceManager) anyResidencyLock() bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return len(m.residencyLocks) > 0
}

// Normal eviction and lock acquisition share inst.mu and the state
// transition. The hard-pressure caller is a separate explicit override.
// No process work occurs under the lock.
func (inst *Instance) beginUnload() error {
	inst.mu.Lock()
	defer inst.mu.Unlock()
	return inst.beginUnloadLocked(nil)
}
func (inst *Instance) beginHardUnload(w workerSafetyWitness) error {
	inst.mu.Lock()
	defer inst.mu.Unlock()
	if !inst.matchesWorkerLocked(w) {
		return fmt.Errorf("stale hard pressure victim")
	}
	return inst.beginUnloadLocked(&w)
}
func (inst *Instance) beginUnloadLocked(hard *workerSafetyWitness) error {
	if inst.ActiveJobs() > 0 {
		return fmt.Errorf("refusing to unload %s: %d active jobs", inst.InstanceID, inst.ActiveJobs())
	}
	if inst.state != "loaded" || inst.loadInFlight.Load() {
		return fmt.Errorf("refusing to unload %s: state %s", inst.InstanceID, inst.state)
	}
	if inst.residencyProtectedLocked() {
		if hard == nil {
			return errResidencyLocked
		}
		inst.loseResidencyLocked("hard_vram_pressure")
	}
	inst.state = "unloading"
	inst.loadedAt = time.Time{}
	return nil
}

// Arbiter's existing API is intentionally unauthenticated on the fleet.
// Residency mutation/status is available only from the actual loopback
// socket (e.g. authenticated Spark SSH). Ignore proxy headers; disallow
// browser-origin requests rather than exposing a local mutation to CSRF.
func residencyLocalRequest(r *http.Request) bool {
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	ip := net.ParseIP(host)
	return err == nil && ip != nil && ip.IsLoopback() && r.Header.Get("Origin") == ""
}
func (a *API) residency(w http.ResponseWriter, r *http.Request) {
	if !residencyLocalRequest(r) {
		writeError(w, http.StatusForbidden, "residency administration is loopback-only; use authenticated host management access")
		return
	}
	a.configMutationMu.Lock()
	defer a.configMutationMu.Unlock()
	id, ok := a.resolveConfiguredModelID(r.PathValue("model_id"))
	if !ok {
		// A broken lock remains explicitly unlockable even if a model has
		// disappeared from the config through a safety or shutdown action.
		id = r.PathValue("model_id")
		if !a.mgr.hasResidencyLock(id) {
			writeError(w, 404, "unknown model")
			return
		}
	}
	switch r.Method {
	case http.MethodGet:
		writeJSON(w, 200, a.mgr.ResidencyStatus(id))
	case http.MethodPut:
		status, err := a.mgr.LockResidentModel(id)
		if err != nil {
			writeJSON(w, 409, map[string]any{"detail": err.Error(), "residency": status})
			return
		}
		writeJSON(w, 200, status)
	case http.MethodDelete:
		status := a.mgr.UnlockResidentModel(id)
		if a.scheduler != nil {
			a.scheduler.Wake()
		}
		writeJSON(w, 200, status)
	}
}
