import { expect, test } from "vitest";
import { markQuotes } from "./quote";

const quoted = (body: string, ...quotes: string[]) =>
  markQuotes(body, quotes).filter((p) => p.quoted).map((p) => p.text);

test("finds a quote despite different case, spacing and typographic marks", () => {
  expect(quoted("Refunds  take 5–10 days.\nThey aren’t instant.", "refunds take 5-10 days")).toEqual([
    "Refunds  take 5–10 days",
  ]);
  expect(quoted("They aren’t instant.", "They aren't instant.")).toEqual(["They aren’t instant"]);
});

test("never loses or reorders text", () => {
  const body = "  İstanbul “office”\n\nopens at 9.  ";
  expect(markQuotes(body, ["office\" opens", "absent"]).map((p) => p.text).join("")).toBe(body);
});

test("merges overlapping quotes", () => {
  expect(quoted("one two three four five", "one two three", "three four")).toEqual(["one two three four"]);
});
