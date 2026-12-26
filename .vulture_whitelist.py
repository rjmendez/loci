# ruff: noqa: F821
# vulture whitelist — intentionally-defined names that are not called locally
# but are part of the public API, MCP tool surface, or hook interface.
#
# Every entry is a claim that vulture's report about that name is wrong, and every
# claim needs a reason someone can re-check. Put new entries under a section that
# says why the name is reachable — which framework calls it, which __all__ exports
# it — not just that it is.
#
# scripts/check_vulture_whitelist.py runs in CI and fails on an entry that no
# longer suppresses anything. An inert entry is either debris to delete or a name
# that has since become genuinely dead and is now hidden by its own exemption;
# both need a human, so neither is allowed to sit here silently.
#
# Keep entries alphabetical within each section.

# ── MCP tool functions (registered via @mcp.tool() decorator, called by the framework)
_ = causal_edges_list
_ = investigation_search
_ = investigation_evidence_precheck
_ = investigation_entity_lookup
_ = investigation_related_cases
_ = entity_list
_ = entity_timeline
_ = investigation_reason
_ = code_memory_correlate
_ = memory_health
_ = memory_self_check
_ = memory_consolidate
_ = memory_demote
_ = memory_retract
_ = memory_restore
_ = memory_confidence
_ = memory_hints
_ = memory_hints_resource
_ = memory_route
_ = memory_surface
_ = procedure_attempt
_ = procedure_search
_ = contract_declare
_ = contract_query
_ = contract_check
_ = wiring_obligation_declare
_ = wiring_obligation_list
_ = wiring_obligation_resolve
_ = rag_context_search
# reflection_loop_seed / reflection_loop_tick / investigation_verify_all were
# here as tool surface with no local caller. scripts/loci_groom.py now calls
# all three (#194), so vulture sees real references and the entries would
# suppress nothing.
_ = reflection_loop_status
_ = causal_infer
_ = conflict_list

# ── Public API exported by memcheck modules

# ── MLOps public entry points (called by loop.py or CLI)

# ── A2A server skill handlers (dispatched dynamically by method name)

# ── glymphatic sweep steps (called by main() via skip set)

# ── event_log public interface

# ── spreading activation public interface

# ── Module flags read outside the scanned tree
# mcp/server.py sets loci.litellm_client.SESSION_FROM_CWD = False; the flag is read in
# loci/litellm_client.py (send_headers), which this vulture run does not scan.
_.SESSION_FROM_CWD

# ── Signal handler parameters (received by OS convention, not read in body)
_ = signum   # signal number param in _sigterm(signum, frame)
_ = frame    # stack frame param in _sigterm(signum, frame)

# ── Server socket variables assigned for binding but not read after bind
_ = client_address  # assigned in TCPServer.__init__ or similar; used by framework

# ── a2a_server HTTP route handlers (registered via @app.get / @app.post)
# The router holds the only reference; no source line names them as a callee.
_ = agent_card_rfc002
_ = agent_card_legacy_alias
_ = extended_card
_ = bootstrap
_ = a2a_endpoint
_ = get_task

# ── MCP surface added after this list was last revised
# All @mcp.tool(). A tool missing from this list is a finding, not a gap:
# `mcp.list_tools()` is the authority, and mcp/tests asserts its count.
# health (@mcp.custom_route) and loci_health left this list once vulture stopped
# reporting them (another name reference satisfies it), as did audit_log and
# memory_promote once server.py itself began calling them.

_ = audit_receipt_lookup
_ = docs_ingest_indexer
_ = docs_recall
_ = finding_resolve
_ = loci_validated_knowledge_promotion
_ = memory_route_counterfactual_simulate
_ = memory_route_policy_optimize
_ = policy_adherence_record
_ = policy_adherence_report
_ = retrieval_selftest

# ── Private helper called only from mcp/tests/ (out of vulture's scanned
# paths -- server.py, mcp/memcheck/, scripts/, a2a_server/server.py -- so a
# test-only caller never satisfies it)
_ = _search_retraction_scope

# ── Cross-module wiring: server.py assigns this attribute on the llm_tools
# module; llm_tools.py (not in vulture's scanned paths) reads it back. Same
# shape as the audit_log/memory_promote case above, but the read lives in a
# module vulture never opens, so no in-repo reference will ever satisfy it.
_ = linked_evidence_fn

# ── pytest module-level marker convention: pytest applies `pytestmark` to
# every test in the module by name convention, never by an explicit call.
_ = pytestmark

# ── socketserver hooks and tuning attributes, read by the stdlib base class
# MemcheckDaemon subclasses ThreadingUnixStreamServer; _Handler subclasses
# BaseRequestHandler. Both names are called through the base, never directly.
_ = handle_error
_ = daemon_threads
_ = request_queue_size

# ── memcheck.VerdictEngine methods reachable from outside this tree
# VerdictEngine is in memcheck/engine.py's __all__ and re-exported from
# memcheck/__init__.py, so "no in-repo caller" does not mean "no caller".
_ = in_memory
_ = recall_decision

# ── sqlite3 connection API
# `conn.row_factory = sqlite3.Row` is a write the stdlib reads back; there is
# no root model that makes this resolvable, so it is suppressed by name.
_ = row_factory

# ── http.server.BaseHTTPRequestHandler dispatch hook
# scripts/hooks/tests/test_pre_tool_grounding.py's _StubGuardianServer subclasses
# BaseHTTPRequestHandler, and so does scripts/rerank_server.py's Handler (GET /health,
# POST /rerank); do_GET and do_POST are called by the base class's request dispatch
# by name convention (do_<METHOD>), never directly in our code.
_ = do_GET
_ = do_POST
# scripts/ollama_lab_relay.py's Relay forwards every method (do_PUT, do_DELETE, do_HEAD,
# do_PATCH, do_OPTIONS = _forward) and sets protocol_version, which the base class reads.
_ = do_PUT
_ = do_DELETE
_ = do_HEAD
_ = do_PATCH
_ = do_OPTIONS
_ = protocol_version

# ── scripts/redteam/loci_adversarial_harness.py dataclass fields
# AttackCase/CaseResult fields are populated positionally/by keyword and read
# via attribute access (case.attack_objective, result.payload_rationale, ...)
# and via dataclasses.asdict() for report serialization; vulture only sees the
# class-body assignment, not the later attribute reads.
_ = attack_objective
_ = atlas_technique
_ = case_name
_ = defender_triage
_ = owasp_category
_ = payload_arguments
_ = payload_rationale
_ = redteam_observation

# ── scripts/stigmergic_consensus.py PheromoneCluster fields
# cluster_id, claim_keys, and independent_agents are populated by keyword in
# _cluster_state() and read back only via dataclasses.asdict(cluster) when
# consensus_gate()/apply_stigmergic_consensus() serialize each cluster into the
# "clusters" list of their returned dict -- the public, JSON-shaped contract
# consumed by scripts/swarm_escalate.py and the swarm_reason MCP tool. Same
# pattern as the AttackCase/CaseResult entries above: vulture only sees the
# class-body assignment, never the asdict() read.
_ = claim_keys
_ = cluster_id
_ = independent_agents

# ── pyrit.prompt_target.common.prompt_target.PromptTarget interface hooks
# _OllamaPromptTarget in scripts/redteam/loci_adversarial_harness.py subclasses
# PyRIT's PromptTarget; both methods are invoked by the PyRIT orchestrator
# through the base class, never called directly in this repo.
_ = _send_prompt_to_target_async
_ = cleanup_target_async

# ── pytest autouse fixtures (requested by pytest by name, never called)
# scripts/tests/test_issue_proposer.py: fails any test that writes the
# operator's real queue/dashboard/ledger files instead of its tmp paths.
_ = _production_files_untouched

# scripts/tests/test_audit_retention.py: requested by name as a test argument;
# it only shortens the findings-lock wait, so the tests never read its value.
_ = fast_lock
