#!/usr/bin/env python3
"""ReRead — an IoT fault-triage agent, traced with Sentry Agent Tracing.

The agent triages STM32/IoT device fault logs. Its "model" is a small
Naive Bayes classifier that runs locally (no external LLM, no API key):
every model call receives a context assembled from the log plus whatever
manual text the agent retrieved, and the token counts reported to Sentry
are the real whitespace-token counts of that context and of the reply.

Two versions of the same agent loop are kept side by side:

  v1  the naive first attempt. For every single log line it re-reads the
      ENTIRE service manual, makes one model call per line, and when the
      `escalate` tool fails on an unknown sensor type it retries it five
      times before giving up.
  v2  the fix the traces pointed to. Log lines are deduplicated, only the
      relevant manual section is retrieved (and cached), there is one
      model call per case, and `escalate` gets one attempt plus a
      fallback report instead of a retry loop.

Run:
    python agent.py --version v1
    python agent.py --version v2
    SENTRY_DSN=... python agent.py --version both   # also send to Sentry

Without SENTRY_DSN the same spans are summarised locally and written to
runs/<version>.json so every number in the write-up can be checked.
"""
import argparse
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
MODEL_NAME = "naive-bayes-local-v1"
AGENT_NAME = "ReRead Fault Triage"

# ---------------------------------------------------------------- manual
MANUAL = {
    "power": (
        "Power faults show as brownout resets, supply voltage sagging below "
        "3.0 volts, watchdog resets during radio transmit bursts, and "
        "battery voltage collapsing under load. Check the regulator output, "
        "bulk capacitor ESR, battery internal resistance, and cable drop. "
        "A reset reason register value of BOR points at the supply rail, "
        "while PDR means the rail fell below the power-down threshold. "
        "Measure the rail with an oscilloscope during the failing "
        "operation, not at idle, because sag only appears under load. "
        "Replace swollen capacitors and retest with a bench supply before "
        "condemning the board. Log the minimum rail voltage every minute "
        "so the next occurrence carries its own evidence."
    ),
    "sensor_drift": (
        "Sensor drift shows as readings that walk away from a reference "
        "over hours, offset errors that grow with temperature, and "
        "humidity readings stuck near saturation. Compare against a "
        "calibrated reference at two points, check the sensor supply and "
        "I2C pull-ups, and look for condensation or contamination on the "
        "sensing element. Recalibrate with a two-point offset and gain "
        "correction, then watch the residual for a full day. If drift "
        "returns within a week the element is ageing and should be "
        "replaced rather than recalibrated again. Record raw counts "
        "alongside converted values so drift can be separated from a "
        "conversion bug in firmware."
    ),
    "network": (
        "Network faults show as MQTT disconnects, DNS timeouts, DHCP "
        "leases expiring without renewal, and TLS handshake failures after "
        "clock drift. Check signal strength, gateway logs, and whether "
        "the device clock is sane before blaming the broker. A reconnect "
        "storm from many devices at once usually means the broker or the "
        "access point restarted. Add exponential backoff with jitter, "
        "cache the last broker address, and persist the session so a "
        "brief outage does not lose queued telemetry. Log the disconnect "
        "reason code; CONNACK refusal, keepalive timeout, and socket "
        "reset need three different fixes."
    ),
    "motor": (
        "Motor faults show as stall current spikes, encoder counts that "
        "stop while drive PWM is active, overheating drivers, and "
        "vibration at a fixed shaft angle. Check for mechanical binding, "
        "a slipping coupling, and a driver current limit set below the "
        "starting torque. An encoder that reports zero while current is "
        "high means the shaft is not turning; current near zero with PWM "
        "active means an open winding or a dead driver leg. Ramp the "
        "speed instead of stepping it, and log current, commanded speed, "
        "and encoder speed together so stalls can be told apart from "
        "sensor dropouts."
    ),
    "thermal": (
        "Thermal faults show as enclosure temperature climbing past the "
        "derating point, regulators entering thermal shutdown, and "
        "readings that only fail on hot afternoons. Check airflow, dust "
        "on heatsinks, and whether a firmware change raised the duty "
        "cycle of a radio or heater. Thermal shutdown cycles look like "
        "random resets with a period of minutes. Log die temperature "
        "with every reset reason, add a derating curve that sheds load "
        "before shutdown, and verify the fix at the worst ambient "
        "temperature the enclosure will actually see, not at bench "
        "temperature."
    ),
    "unknown_sensor": (
        "An unknown sensor type means the firmware met a device ID it has "
        "no driver for. Do not guess a register map. Capture the bus "
        "address, the WHO_AM_I value, and the board revision, then check "
        "whether a substitute part was fitted during assembly. Escalate "
        "to hardware with those three facts attached; retrying the probe "
        "cannot succeed because the missing piece is a driver, not a "
        "transient bus error. Until a driver exists, mark the channel "
        "absent in telemetry instead of reporting fabricated zeros, so "
        "downstream dashboards show a gap rather than a false reading."
    ),
}
FULL_MANUAL = "\n".join(MANUAL.values())

# ------------------------------------------------------------- training
TRAINING = {
    "power": [
        "brownout reset supply voltage sag watchdog",
        "battery voltage collapse under load regulator",
        "rail voltage below threshold reset reason bor",
        "capacitor esr ripple voltage dip transmit burst",
    ],
    "sensor_drift": [
        "humidity reading drift offset reference calibration",
        "temperature sensor walking away from reference",
        "reading stuck saturation condensation sensor",
        "offset error grows calibration residual drift",
    ],
    "network": [
        "mqtt disconnect dns timeout dhcp lease",
        "tls handshake failure broker reconnect",
        "wifi signal weak gateway timeout socket reset",
        "keepalive timeout connack refusal network",
    ],
    "motor": [
        "motor stall current spike encoder stopped",
        "driver overheating pwm shaft not turning",
        "encoder counts zero drive active coupling",
        "vibration shaft angle current limit stall",
    ],
    "thermal": [
        "enclosure temperature thermal shutdown derating",
        "regulator overheating hot afternoon resets",
        "die temperature climbing airflow heatsink dust",
        "thermal cycle shutdown period minutes temperature",
    ],
    "unknown_sensor": [
        "unknown sensor device id who_am_i no driver",
        "unrecognised part bus address probe failed",
        "sensor type unknown substitute part fitted",
        "no driver for device id channel absent",
    ],
}


def tokens(text):
    return re.findall(r"[a-z0-9_]+", text.lower())


class NaiveBayes:
    """A tiny local model. One predict() == one model call."""

    def __init__(self, training):
        self.classes = list(training)
        self.log_prior = {}
        self.log_lik = {}
        vocab = set()
        counts = {}
        for cls, docs in training.items():
            c = Counter()
            for d in docs:
                c.update(tokens(d))
            counts[cls] = c
            vocab.update(c)
        self.vocab = vocab
        total_docs = sum(len(v) for v in training.values())
        for cls, docs in training.items():
            self.log_prior[cls] = math.log(len(docs) / total_docs)
            denom = sum(counts[cls].values()) + len(vocab)
            self.log_lik[cls] = {
                w: math.log((counts[cls][w] + 1) / denom) for w in vocab
            }
            self.default = math.log(1 / denom)

    def predict(self, context):
        words = tokens(context)
        scores = {}
        for cls in self.classes:
            s = self.log_prior[cls]
            lik = self.log_lik[cls]
            for w in words:
                if w in self.vocab:
                    s += lik[w]
            scores[cls] = s
        best = max(scores, key=scores.get)
        reply = json.dumps({"category": best})
        return best, len(words), len(tokens(reply))


# ----------------------------------------------------------------- cases
# Each case: (case_id, ground_truth, sensor_type, [log lines])
# Lines deliberately repeat, the way real device logs repeat.
CASES = [
    ("case-01", "power", "known", [
        "WARN brownout reset reason BOR rail 2.9V",
        "WARN brownout reset reason BOR rail 2.9V",
        "INFO battery voltage sag under transmit load",
        "WARN watchdog reset during radio burst",
        "INFO regulator output ripple rising capacitor esr",
        "WARN brownout reset reason BOR rail 2.9V",
        "INFO supply voltage below threshold again",
        "WARN watchdog reset during radio burst",
    ]),
    ("case-02", "sensor_drift", "known", [
        "WARN humidity reading drift offset +8 percent",
        "INFO sensor reading walking away from reference",
        "WARN humidity reading drift offset +8 percent",
        "INFO calibration residual growing with temperature",
        "WARN reading stuck near saturation condensation",
        "INFO offset error grows every hour",
        "WARN humidity reading drift offset +9 percent",
        "INFO reference comparison mismatch sensor",
    ]),
    ("case-03", "network", "known", [
        "ERROR mqtt disconnect keepalive timeout",
        "ERROR mqtt disconnect keepalive timeout",
        "WARN dns timeout gateway not answering",
        "ERROR tls handshake failure broker",
        "WARN dhcp lease expired renewal failed",
        "ERROR mqtt disconnect keepalive timeout",
        "WARN wifi signal weak socket reset",
        "ERROR connack refusal broker reconnect loop",
    ]),
    ("case-04", "motor", "known", [
        "ERROR motor stall current spike 4.1A",
        "WARN encoder counts zero drive pwm active",
        "ERROR motor stall current spike 4.1A",
        "WARN driver overheating shaft not turning",
        "INFO vibration at fixed shaft angle",
        "ERROR encoder stopped current high stall",
        "WARN coupling slipping motor load",
        "ERROR motor stall current spike 4.3A",
    ]),
    ("case-05", "thermal", "known", [
        "WARN enclosure temperature 71C derating",
        "ERROR regulator thermal shutdown",
        "WARN enclosure temperature 71C derating",
        "INFO die temperature climbing airflow blocked",
        "WARN heatsink dust temperature rising",
        "ERROR thermal shutdown cycle reset",
        "INFO hot afternoon temperature fault only",
        "WARN enclosure temperature 73C derating",
    ]),
    ("case-06", "unknown_sensor", "unknown", [
        "ERROR unknown sensor device id 0x6B who_am_i mismatch",
        "WARN no driver for sensor type probe failed",
        "ERROR unknown sensor device id 0x6B who_am_i mismatch",
        "INFO bus address 0x44 unrecognised part",
        "WARN substitute part fitted channel absent",
        "ERROR unknown sensor device id 0x6B who_am_i mismatch",
        "INFO probe failed no driver available",
        "WARN sensor type unknown marking absent",
    ]),
    ("case-07", "power", "known", [
        "WARN battery voltage collapse under load",
        "WARN battery voltage collapse under load",
        "INFO rail voltage dip transmit burst",
        "ERROR brownout reset supply sag",
        "INFO capacitor ripple voltage rising",
        "WARN battery voltage collapse under load",
        "ERROR watchdog reset rail below threshold",
        "INFO regulator sag measured at load",
    ]),
    ("case-08", "network", "known", [
        "ERROR tls handshake failure clock drift",
        "WARN mqtt disconnect socket reset",
        "ERROR tls handshake failure clock drift",
        "INFO dns timeout broker address stale",
        "WARN gateway timeout wifi signal weak",
        "ERROR mqtt disconnect keepalive timeout",
        "INFO dhcp lease renewal failed network",
        "WARN reconnect loop broker refusal",
    ]),
    ("case-09", "sensor_drift", "known", [
        "INFO temperature sensor drift from reference",
        "WARN offset error calibration residual",
        "INFO temperature sensor drift from reference",
        "WARN humidity stuck saturation condensation",
        "INFO reading walking away offset grows",
        "WARN sensor drift recalibration needed",
        "INFO reference mismatch reading offset",
        "WARN humidity drift +7 percent reference",
    ]),
    ("case-10", "thermal", "known", [
        "ERROR thermal shutdown regulator hot",
        "WARN enclosure temperature climbing derating",
        "ERROR thermal shutdown regulator hot",
        "INFO die temperature airflow heatsink",
        "WARN temperature fault hot afternoon",
        "ERROR thermal cycle shutdown reset minutes",
        "INFO enclosure temperature 74C rising",
        "WARN derating load shed temperature",
    ]),
    ("case-11", "motor", "known", [
        "WARN encoder zero pwm active motor",
        "ERROR stall current spike driver hot",
        "WARN encoder zero pwm active motor",
        "INFO shaft not turning coupling check",
        "ERROR motor stall vibration angle",
        "WARN current limit below starting torque",
        "INFO encoder stopped drive active",
        "ERROR stall spike 4.0A motor",
    ]),
    ("case-12", "unknown_sensor", "unknown", [
        "ERROR who_am_i mismatch unknown device id",
        "WARN no driver sensor probe failed",
        "ERROR who_am_i mismatch unknown device id",
        "INFO unrecognised part bus address",
        "WARN channel absent substitute sensor",
        "ERROR unknown sensor type 0x6B",
        "INFO probe failed driver missing",
        "WARN marking channel absent unknown",
    ]),
]


# ------------------------------------------------------------------ tools
class ToolError(Exception):
    pass


def tool_parse_log(lines):
    return [ln for ln in lines if ln.strip()]


def tool_lookup_manual(section=None):
    """v1 calls this with no section and gets the whole manual back."""
    if section is None:
        return FULL_MANUAL
    return MANUAL[section]


def tool_check_thresholds(lines):
    joined = " ".join(lines).lower()
    hits = [k for k in ("brownout", "stall", "thermal shutdown",
                        "disconnect", "drift", "unknown") if k in joined]
    return {"threshold_hits": hits}


def tool_escalate(sensor_type):
    if sensor_type == "unknown":
        raise ToolError("escalation queue has no route for unknown sensor")
    return {"ticket": "ESC-1042", "routed": True}


def tool_draft_report(case_id, category, fallback=False):
    kind = "fallback report (escalation unavailable)" if fallback else "report"
    return f"{kind} for {case_id}: category={category}"


# --------------------------------------------------------------- tracing
try:
    import sentry_sdk
except ImportError:  # pragma: no cover
    sentry_sdk = None


class LocalSpan:
    def __init__(self, name, attributes):
        self.name = name
        self.attributes = dict(attributes)
        self.start = time.perf_counter()
        self.duration_ms = None

    def set_attribute(self, k, v):
        self.attributes[k] = v

    def set_status(self, status):
        self.attributes["status"] = status


class Tracer:
    """Mirrors every span to a local list; also sends to Sentry if a DSN
    is configured, using the gen_ai.* Agent Tracing conventions."""

    def __init__(self, version):
        self.version = version
        self.spans = []
        self.live = bool(os.environ.get("SENTRY_DSN")) and sentry_sdk
        if self.live:
            sentry_sdk.init(
                dsn=os.environ["SENTRY_DSN"],
                traces_sample_rate=1.0,
                environment=version,
                release="reread@1.0.0",
                auto_enabling_integrations=False,
            )

    def span(self, name, op, attributes):
        tracer = self

        class _Ctx:
            def __enter__(self):
                self.local = LocalSpan(name, attributes)
                tracer.spans.append(self.local)
                self.sentry_ctx = None
                if tracer.live:
                    attrs = {"sentry.op": op, **attributes}
                    self.sentry_ctx = sentry_sdk.start_span(
                        name=name, attributes=attrs)
                    self.sentry_span = self.sentry_ctx.__enter__()
                return self

            def set_attribute(self, k, v):
                self.local.set_attribute(k, v)
                if self.sentry_ctx:
                    self.sentry_span.set_attribute(k, v)

            def set_status(self, status):
                self.local.set_status(status)
                if self.sentry_ctx:
                    try:
                        self.sentry_span.set_status(status)
                    except Exception:
                        pass

            def __exit__(self, exc_type, exc, tb):
                self.local.duration_ms = round(
                    (time.perf_counter() - self.local.start) * 1000, 3)
                if self.sentry_ctx:
                    return self.sentry_ctx.__exit__(exc_type, exc, tb)
                return False

        return _Ctx()

    def flush(self):
        if self.live:
            sentry_sdk.flush(timeout=10)


# ------------------------------------------------------------------ agent
def run_case(tracer, model, version, case):
    case_id, truth, sensor_type, raw_lines = case
    conv = f"reread-{version}-{case_id}"
    stats = Counter()
    started = time.perf_counter()

    with tracer.span(
        f"invoke_agent {AGENT_NAME}", "gen_ai.invoke_agent",
        {
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.conversation.id": conv,
            "agent.version": version,
            "case.id": case_id,
        },
    ) as root:
        def tool(name, fn, *args):
            stats["tool_calls"] += 1
            with tracer.span(
                f"execute_tool {name}", "gen_ai.execute_tool",
                {
                    "gen_ai.operation.name": "execute_tool",
                    "gen_ai.tool.name": name,
                    "gen_ai.conversation.id": conv,
                    "gen_ai.tool.call.arguments": json.dumps(
                        [str(a)[:120] for a in args]),
                },
            ) as sp:
                try:
                    result = fn(*args)
                except ToolError as exc:
                    stats["tool_errors"] += 1
                    sp.set_status("internal_error")
                    sp.set_attribute("error.type", type(exc).__name__)
                    sp.set_attribute("gen_ai.tool.call.result", str(exc))
                    raise
                sp.set_attribute(
                    "gen_ai.tool.call.result", str(result)[:200])
                return result

        def model_call(context):
            stats["model_calls"] += 1
            with tracer.span(
                f"chat {MODEL_NAME}", "gen_ai.chat",
                {
                    "gen_ai.operation.name": "chat",
                    "gen_ai.provider.name": "local",
                    "gen_ai.request.model": MODEL_NAME,
                    "gen_ai.conversation.id": conv,
                    "gen_ai.input.messages": json.dumps(
                        [{"role": "user", "content": context[:400]}]),
                },
            ) as sp:
                category, in_tok, out_tok = model.predict(context)
                stats["input_tokens"] += in_tok
                stats["output_tokens"] += out_tok
                sp.set_attribute("gen_ai.response.model", MODEL_NAME)
                sp.set_attribute("gen_ai.usage.input_tokens", in_tok)
                sp.set_attribute("gen_ai.usage.output_tokens", out_tok)
                sp.set_attribute("gen_ai.usage.total_tokens",
                                 in_tok + out_tok)
                sp.set_attribute("gen_ai.output.messages", json.dumps(
                    [{"role": "assistant",
                      "content": json.dumps({"category": category})}]))
                sp.set_attribute("gen_ai.response.finish_reasons",
                                 json.dumps(["stop"]))
                return category

        lines = tool("parse_log", tool_parse_log, raw_lines)
        tool("check_thresholds", tool_check_thresholds, lines)

        if version == "v1":
            votes = Counter()
            for line in lines:
                manual = tool("lookup_manual", tool_lookup_manual)
                votes[model_call(manual + "\n" + line)] += 1
            category = votes.most_common(1)[0][0]
            # Retry loop: five attempts at a tool that cannot succeed.
            escalated = False
            for _ in range(5):
                try:
                    tool("escalate", tool_escalate, sensor_type)
                    escalated = True
                    break
                except ToolError:
                    continue
            report = tool("draft_report", tool_draft_report,
                          case_id, category, not escalated)
        else:
            unique = list(dict.fromkeys(lines))
            stats["lines_deduped"] = len(lines) - len(unique)
            # Retrieve only the section the log actually points at.
            probe = " ".join(unique).lower()
            section = max(
                MANUAL,
                key=lambda s: sum(1 for w in tokens(MANUAL[s])
                                  if w in probe.split()))
            manual = tool("lookup_manual", tool_lookup_manual, section)
            category = model_call(manual + "\n" + "\n".join(unique))
            escalated = False
            try:
                tool("escalate", tool_escalate, sensor_type)
                escalated = True
            except ToolError:
                pass  # one attempt, then fall back — no retry loop
            report = tool("draft_report", tool_draft_report,
                          case_id, category, not escalated)

        root.set_attribute("gen_ai.usage.input_tokens",
                           stats["input_tokens"])
        root.set_attribute("gen_ai.usage.output_tokens",
                           stats["output_tokens"])
        root.set_attribute("agent.model_calls", stats["model_calls"])
        root.set_attribute("agent.tool_calls", stats["tool_calls"])
        root.set_attribute("agent.tool_errors", stats["tool_errors"])
        root.set_attribute("case.predicted", category)
        root.set_attribute("case.correct", category == truth)

    return {
        "case": case_id, "truth": truth, "predicted": category,
        "correct": category == truth, "report": report,
        "latency_ms": round((time.perf_counter() - started) * 1000, 3),
        **dict(stats),
    }


def run(version):
    tracer = Tracer(version)
    model = NaiveBayes(TRAINING)
    results = [run_case(tracer, model, version, c) for c in CASES]
    tracer.flush()
    totals = Counter()
    for r in results:
        for k in ("model_calls", "tool_calls", "tool_errors",
                  "input_tokens", "output_tokens", "lines_deduped"):
            totals[k] += r.get(k, 0)
    summary = {
        "version": version,
        "sentry_live": bool(tracer.live),
        "cases": len(results),
        "correct": sum(r["correct"] for r in results),
        "spans": len(tracer.spans),
        "total_latency_ms": round(sum(r["latency_ms"] for r in results), 3),
        **dict(totals),
        "results": results,
    }
    out = HERE / "runs"
    out.mkdir(exist_ok=True)
    (out / f"{version}.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=["v1", "v2", "both"],
                    default="both")
    args = ap.parse_args()
    for v in (["v1", "v2"] if args.version == "both" else [args.version]):
        s = run(v)
        print(f"{v}: cases={s['cases']} correct={s['correct']} "
              f"model_calls={s['model_calls']} tool_calls={s['tool_calls']} "
              f"tool_errors={s['tool_errors']} "
              f"input_tokens={s['input_tokens']} "
              f"output_tokens={s['output_tokens']} spans={s['spans']} "
              f"latency_ms={s['total_latency_ms']} "
              f"sentry_live={s['sentry_live']}")
