import { appendFileSync } from "node:fs";

export default function observe(pi) {
  pi.on("before_provider_request", ({ payload }) => {
    appendFileSync("/trace/events.jsonl", `${JSON.stringify(payload)}\n`);
  });
}
