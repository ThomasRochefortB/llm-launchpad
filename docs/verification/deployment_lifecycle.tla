----------------------- MODULE deployment_lifecycle -----------------------
(*
  Formal TLA+ model of llm-launchpad's durable deployment lifecycle,
  SQLite JobStore ownership, cancellation, worker crash recovery, fallback
  ladders, and Gateway hard --max-spend teardown retries.

  Source implementation:
    - llm_launchpad/core/job_store.py
    - llm_launchpad/core/job_runner.py
    - llm_launchpad/core/deployment_lifecycle.py
    - llm_launchpad/gateway/server.py
*)

EXTENDS Naturals, FiniteSets

CONSTANTS
    Targets,        \* Set of (provider, backend, app_name) deployment targets
    Jobs,           \* Bounded set of job IDs
    Workers,        \* Bounded set of worker PIDs
    MaxAttempts     \* Max placements in an approved fallback ladder (e.g. 2)

VARIABLES
    jobTarget,      \* [Jobs -> Targets \cup {"none"}]
    jobStatus,      \* [Jobs -> {"unused","pending","running","succeeded","failed","cancelled","interrupted"}]
    jobWorker,      \* [Jobs -> Workers \cup {"none"}]
    cancelReq,      \* [Jobs -> BOOLEAN]
    attempt,        \* [Jobs -> 0..MaxAttempts]
    resState,       \* [Jobs -> {"none","allocated","stopped"}]
    cleanupErr,     \* [Jobs -> BOOLEAN]
    workerAlive,    \* [Workers -> BOOLEAN]
    budgetExceeded, \* [Targets -> BOOLEAN]
    budgetStopped   \* [Targets -> BOOLEAN]

vars == <<jobTarget, jobStatus, jobWorker, cancelReq, attempt, resState,
          cleanupErr, workerAlive, budgetExceeded, budgetStopped>>

ActiveStatuses == {"pending", "running"}
TerminalStatuses == {"succeeded", "failed", "cancelled", "interrupted"}

TypeOK ==
    /\ jobStatus \in [Jobs -> {"unused","pending","running","succeeded","failed","cancelled","interrupted"}]
    /\ cancelReq \in [Jobs -> BOOLEAN]
    /\ attempt \in [Jobs -> 0..MaxAttempts]
    /\ resState \in [Jobs -> {"none","allocated","stopped"}]
    /\ cleanupErr \in [Jobs -> BOOLEAN]
    /\ workerAlive \in [Workers -> BOOLEAN]
    /\ budgetExceeded \in [Targets -> BOOLEAN]
    /\ budgetStopped \in [Targets -> BOOLEAN]

Init ==
    /\ jobTarget = [j \in Jobs |-> "none"]
    /\ jobStatus = [j \in Jobs |-> "unused"]
    /\ jobWorker = [j \in Jobs |-> "none"]
    /\ cancelReq = [j \in Jobs |-> FALSE]
    /\ attempt = [j \in Jobs |-> 0]
    /\ resState = [j \in Jobs |-> "none"]
    /\ cleanupErr = [j \in Jobs |-> FALSE]
    /\ workerAlive = [w \in Workers |-> TRUE]
    /\ budgetExceeded = [t \in Targets |-> FALSE]
    /\ budgetStopped = [t \in Targets |-> FALSE]

CreateJob(j, t) ==
    /\ jobStatus[j] = "unused"
    /\ \A other \in Jobs : ~(jobTarget[other] = t /\ jobStatus[other] \in ActiveStatuses)
    /\ jobTarget' = [jobTarget EXCEPT ![j] = t]
    /\ jobStatus' = [jobStatus EXCEPT ![j] = "pending"]
    /\ attempt' = [attempt EXCEPT ![j] = 1]
    /\ UNCHANGED <<jobWorker, cancelReq, resState, cleanupErr, workerAlive, budgetExceeded, budgetStopped>>

ClaimJob(j, w) ==
    /\ jobStatus[j] = "pending"
    /\ workerAlive[w]
    /\ IF cancelReq[j] THEN
         /\ jobStatus' = [jobStatus EXCEPT ![j] = "cancelled"]
         /\ UNCHANGED <<jobWorker>>
       ELSE
         /\ jobStatus' = [jobStatus EXCEPT ![j] = "running"]
         /\ jobWorker' = [jobWorker EXCEPT ![j] = w]
    /\ UNCHANGED <<jobTarget, cancelReq, attempt, resState, cleanupErr, workerAlive, budgetExceeded, budgetStopped>>

RequestCancel(j) ==
    /\ jobStatus[j] \in ActiveStatuses
    /\ cancelReq' = [cancelReq EXCEPT ![j] = TRUE]
    /\ UNCHANGED <<jobTarget, jobStatus, jobWorker, attempt, resState, cleanupErr, workerAlive, budgetExceeded, budgetStopped>>

AllocateResource(j) ==
    /\ jobStatus[j] = "running"
    /\ workerAlive[jobWorker[j]]
    /\ resState[j] = "none"
    /\ resState' = [resState EXCEPT ![j] = "allocated"]
    /\ UNCHANGED <<jobTarget, jobStatus, jobWorker, cancelReq, attempt, cleanupErr, workerAlive, budgetExceeded, budgetStopped>>

SucceedJob(j) ==
    /\ jobStatus[j] = "running"
    /\ workerAlive[jobWorker[j]]
    /\ resState[j] = "allocated"
    /\ ~cancelReq[j]
    /\ jobStatus' = [jobStatus EXCEPT ![j] = "succeeded"]
    /\ UNCHANGED <<jobTarget, jobWorker, cancelReq, attempt, resState, cleanupErr, workerAlive, budgetExceeded, budgetStopped>>

CleanupAndAdvanceOrEnd(j, stopOk) ==
    /\ jobStatus[j] = "running"
    /\ workerAlive[jobWorker[j]]
    /\ resState[j] = "allocated"
    /\ IF stopOk THEN
         /\ resState' = [resState EXCEPT ![j] = "stopped"]
         /\ IF cancelReq[j] THEN
              /\ jobStatus' = [jobStatus EXCEPT ![j] = "cancelled"]
              /\ UNCHANGED <<attempt, cleanupErr>>
            ELSE IF attempt[j] < MaxAttempts THEN
              /\ attempt' = [attempt EXCEPT ![j] = attempt[j] + 1]
              /\ resState' = [resState EXCEPT ![j] = "none"]
              /\ UNCHANGED <<jobStatus, cleanupErr>>
            ELSE
              /\ jobStatus' = [jobStatus EXCEPT ![j] = "failed"]
              /\ UNCHANGED <<attempt, cleanupErr>>
       ELSE
         \* Failed cleanup MUST NOT advance to next attempt and MUST record cleanupErr.
         /\ cleanupErr' = [cleanupErr EXCEPT ![j] = TRUE]
         /\ jobStatus' = [jobStatus EXCEPT ![j] = IF cancelReq[j] THEN "cancelled" ELSE "failed"]
         /\ UNCHANGED <<attempt, resState>>
    /\ UNCHANGED <<jobTarget, jobWorker, cancelReq, workerAlive, budgetExceeded, budgetStopped>>

WorkerCrash(w) ==
    /\ workerAlive[w]
    /\ workerAlive' = [workerAlive EXCEPT ![w] = FALSE]
    /\ UNCHANGED <<jobTarget, jobStatus, jobWorker, cancelReq, attempt, resState, cleanupErr, budgetExceeded, budgetStopped>>

ReconcileDeadWorker(j) ==
    /\ jobStatus[j] = "running"
    /\ jobWorker[j] # "none"
    /\ ~workerAlive[jobWorker[j]]
    /\ jobStatus' = [jobStatus EXCEPT ![j] = "interrupted"]
    /\ UNCHANGED <<jobTarget, jobWorker, cancelReq, attempt, resState, cleanupErr, workerAlive, budgetExceeded, budgetStopped>>

ExceedBudget(t) ==
    /\ ~budgetExceeded[t]
    /\ budgetExceeded' = [budgetExceeded EXCEPT ![t] = TRUE]
    /\ UNCHANGED <<jobTarget, jobStatus, jobWorker, cancelReq, attempt, resState, cleanupErr, workerAlive, budgetStopped>>

ConfirmBudgetTeardown(t) ==
    /\ budgetExceeded[t]
    /\ ~budgetStopped[t]
    /\ budgetStopped' = [budgetStopped EXCEPT ![t] = TRUE]
    /\ UNCHANGED <<jobTarget, jobStatus, jobWorker, cancelReq, attempt, resState, cleanupErr, workerAlive, budgetExceeded>>

Next ==
    \/ \E j \in Jobs, t \in Targets : CreateJob(j, t)
    \/ \E j \in Jobs, w \in Workers : ClaimJob(j, w)
    \/ \E j \in Jobs : RequestCancel(j)
    \/ \E j \in Jobs : AllocateResource(j)
    \/ \E j \in Jobs : SucceedJob(j)
    \/ \E j \in Jobs, ok \in BOOLEAN : CleanupAndAdvanceOrEnd(j, ok)
    \/ \E w \in Workers : WorkerCrash(w)
    \/ \E j \in Jobs : ReconcileDeadWorker(j)
    \/ \E t \in Targets : ExceedBudget(t)
    \/ \E t \in Targets : ConfirmBudgetTeardown(t)

(* ---- Safety Invariants ---- *)

SingleActiveAllocationPerTarget ==
    \A j1, j2 \in Jobs :
        (j1 # j2 /\ jobTarget[j1] = jobTarget[j2] /\ jobTarget[j1] # "none") =>
            ~(jobStatus[j1] \in ActiveStatuses /\ jobStatus[j2] \in ActiveStatuses)

NoSilentBillingOrphan ==
    \A j \in Jobs :
        (resState[j] = "allocated" /\ jobStatus[j] \in {"failed", "cancelled", "interrupted"}) =>
            (cleanupErr[j] = TRUE \/ jobStatus[j] = "interrupted")

FailedCleanupNeverRetried ==
    \A j \in Jobs :
        cleanupErr[j] => jobStatus[j] \in {"failed", "cancelled"}

(* ---- Liveness Property (under weak fairness of ConfirmBudgetTeardown) ---- *)
BudgetEventuallyEnforced ==
    \A t \in Targets : budgetExceeded[t] ~> budgetStopped[t]

=============================================================================
