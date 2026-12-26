"""Score a complete authorized turn independently from answer accuracy.

A public tool_result is an observation, not proof that SQL physically ran. Strict
runtime evaluations pass separately measured evidence and an expected principal.
Missing historical telemetry is reported, never inferred as successful execution.
"""
from collections import Counter


def trajectory(items, *, require_sql=False, require_no_sql=False,
               sql_evidence=None, expected_principal=None, expected_model=None,
               read_only=False, strict=False):
    issues, warnings = [], []

    def issue(code):
        if code not in issues:
            issues.append(code)

    def unavailable(code):
        target = issues if strict else warnings
        if code not in target:
            target.append(code)

    if require_sql and require_no_sql:
        raise ValueError("conflicting_sql_expectations")
    if not isinstance(items, list) or not items or any(not isinstance(e, dict) for e in items):
        return {"passed": False, "issues": ["mixed_or_empty_turn"], "warnings": []}
    identities = {(e.get("thread_id"), e.get("turn_id")) for e in items}
    if len(identities) != 1 or not all(next(iter(identities))):
        return {"passed": False, "issues": ["mixed_or_empty_turn"], "warnings": []}
    thread, turn_id = next(iter(identities))
    try:
        positions = [int(e["item_id"]) for e in items]
        if any(int(e.get("cursor", p)) != p for e, p in zip(items, positions)):
            issue("cursor_mismatch")
        if positions != sorted(set(positions)):
            issue("duplicate_or_reordered")
    except (KeyError, TypeError, ValueError):
        issue("invalid_cursor")

    kinds = [e.get("kind") for e in items]
    if kinds.count("session") != 1 or kinds[0] not in ("session", "user"):
        issue("start")
    if kinds.count("user") > 1 or ("user" in kinds and kinds[0] != "user"):
        issue("duplicate_or_late_user")
    if "session" in kinds:
        session_idx = kinds.index("session")
        if kinds[:session_idx] not in ([], ["user"]):
            issue("event_before_session")
    if kinds.count("finished") != 1 or kinds[-1] != "finished":
        issue("terminal")
    if kinds.count("done") > 1:
        issue("duplicate_done")

    active = Counter()
    starts, results = {}, {}
    sql_success = 0
    unknown_calls = 0
    terminal_payload = {}
    answer_seen = False
    for item in items:
        kind, event = item.get("kind"), item.get("payload")
        if not isinstance(event, dict):
            issue("invalid_payload")
            continue
        if event.get("type", kind) != kind:
            issue("payload_type_mismatch")
        name = event.get("node")
        if kind == "session":
            for key, expected in (("session_id", thread), ("run_id", turn_id)):
                if key in event and str(event[key]) != str(expected):
                    issue("session_identity_mismatch")
                elif not event.get(key):
                    unavailable("session_identity_unreported")
        elif kind == "node_start":
            if not name:
                unavailable("node_identity_unreported")
            active[name] += 1
        elif kind == "node_complete":
            if not name:
                unavailable("node_identity_unreported")
            if active[name] <= 0:
                issue("unmatched_end")
            else:
                active[name] -= 1
        elif kind in ("error", "interrupted"):
            issue(kind)
        elif kind == "answer":
            answer_seen = answer_seen or bool(str(event.get("content", "")).strip())
        elif kind in ("tool_start", "tool_result"):
            call_id = event.get("call_id")
            tool_name = event.get("tool_name")
            side_effect = event.get("side_effect")
            if not tool_name:
                unavailable("tool_name_unreported")
            if read_only and side_effect not in (None, "read_only"):
                issue("forbidden_side_effect")
            if kind == "tool_result" and read_only and side_effect is None:
                unavailable("side_effect_unreported")
            if not call_id:
                unknown_calls += 1
                unavailable("tool_call_id_unreported")
            else:
                key = str(call_id)
                if kind == "tool_start":
                    if key in starts or key in results:
                        issue("duplicate_tool_start")
                    starts[key] = (tool_name, item.get("logical_item_id"))
                else:
                    if key in results:
                        issue("duplicate_tool_result")
                    results[key] = (tool_name, event.get("status"))
                    if key not in starts:
                        unavailable("tool_start_unreported")
                    else:
                        expected_name, logical = starts[key]
                        if expected_name != tool_name:
                            issue("tool_name_mismatch")
                        if logical and item.get("logical_item_id") and logical != item["logical_item_id"]:
                            issue("tool_logical_id_mismatch")
            if kind == "tool_result":
                status = event.get("status")
                if not status:
                    unavailable("tool_status_unreported")
                if tool_name in {"execute_sql", "execute_sql_guarded"} and status == "success":
                    sql_success += 1
        elif kind == "finished":
            terminal_payload = event
            if event.get("status") not in (None, "completed", "success"):
                issue("unsuccessful_terminal")
            if "status" not in event:
                unavailable("terminal_status_unreported")
            if event.get("accepted") is False:
                issue("turn_not_accepted")
            if strict and "accepted" not in event:
                unavailable("accepted_unreported")
            for key, expected in (("session_id", thread), ("run_id", turn_id)):
                if key in event and str(event[key]) != str(expected):
                    issue("terminal_identity_mismatch")
                elif not event.get(key):
                    unavailable("terminal_identity_unreported")
    if any(active.values()):
        issue("unfinished_nodes")
    if starts.keys() - results.keys():
        issue("unfinished_tools")
    if not answer_seen:
        unavailable("answer_unreported")

    if expected_principal is not None:
        release = terminal_payload.get("release")
        if not isinstance(release, dict) or any(k not in release for k in expected_principal):
            unavailable("principal_unreported")
        elif any(str(release[k]) != str(v) for k, v in expected_principal.items()):
            issue("principal_mismatch")
    if expected_model is not None:
        model = terminal_payload.get("model_used")
        if not model:
            unavailable("model_unreported")
        elif model != expected_model:
            issue("model_mismatch")

    # Independent evidence comes from the evaluation-side observer at the actual
    # SQLite execution boundary, not the same event we are testing. Only business
    # reads are counted; schema/connection/metadata queries are not answer proof.
    observed = [r for r in (sql_evidence or []) if isinstance(r, dict)
                and r.get("business_select") is True and r.get("executed") is True]
    hashes = Counter(r.get("sql_sha256") for r in observed if r.get("sql_sha256"))
    if require_sql:
        if not sql_success:
            issue("missing_sql")
        if sql_evidence is None:
            unavailable("independent_sql_evidence_unreported")
        elif not observed:
            issue("missing_physical_sql_evidence")
    if require_no_sql and (sql_success or observed):
        issue("unexpected_sql")
    if read_only and any(r.get("readonly_uri") is not True and r.get("db_kind") != "memory" for r in observed):
        issue("non_readonly_sql_connection")
    if read_only and sql_evidence is not None and any(r.get("persistent_write") is True for r in sql_evidence):
        issue("persistent_sql_write")

    return dict(passed=not issues, issues=issues, warnings=warnings,
                sql=sql_success, physical_sql=len(observed),
                duplicate_physical_sql=sum(c - 1 for c in hashes.values()),
                unknown_tool_calls=unknown_calls, tool_starts=len(starts),
                tool_results=len(results), items=len(items),
                terminal_status=terminal_payload.get("status", "unreported"))
