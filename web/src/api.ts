export type Reader = { id: string; name: string; is_editor: boolean; groups: string[] };
export type Source = {
  number: number; document_id: string; title: string; url: string; heading: string; body: string;
};
export type Citation = { source: number; quote: string };
export type ServerEvent =
  | { event: "sources"; data: { sources: Source[]; timings_ms: Record<string, number> } }
  | { event: "claim"; data: { text: string; citations: Citation[] } }
  | { event: "withheld"; data: { count: number } }
  | { event: "refusal"; data: { reason: string } }
  | { event: "missing"; data: { text: string } }
  | { event: "error"; data: { message: string } }
  | { event: "done"; data: { input_tokens: number; output_tokens: number } };

type Recording = {
  model: string;
  readers: (Reader & { readable_documents: number })[];
  questions: string[];
  answers: Record<string, ServerEvent[]>;
};

/** The public demo has no server: it replays answers recorded from a real run. */
export const RECORDED = import.meta.env.VITE_RECORDED === "1";

let recording: Promise<Recording> | undefined;
export const loadRecording = () =>
  (recording ??= fetch("demo.json").then((r) => r.json() as Promise<Recording>));

const tokens = new Map<string, string>();

async function call<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) throw new Error(`The server answered ${response.status}.`);
  return response.json() as Promise<T>;
}

async function authorised(reader: string): Promise<HeadersInit> {
  if (!tokens.has(reader)) {
    const { token } = await call<{ token: string }>("/api/demo/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: reader }),
    });
    tokens.set(reader, token);
  }
  return { Authorization: `Bearer ${tokens.get(reader)}`, "Content-Type": "application/json" };
}

export async function readers(): Promise<Reader[]> {
  return RECORDED ? (await loadRecording()).readers : call<Reader[]>("/api/demo/users");
}

export async function readable(reader: string): Promise<number> {
  if (RECORDED) {
    const found = (await loadRecording()).readers.find((r) => r.id === reader);
    return found?.readable_documents ?? 0;
  }
  const headers = await authorised(reader);
  return (await call<{ readable_documents: number }>("/api/me", { headers })).readable_documents;
}

export async function* ask(
  reader: string, question: string, signal: AbortSignal,
): AsyncGenerator<ServerEvent> {
  if (RECORDED) {
    for (const event of (await loadRecording()).answers[`${reader}|${question}`] ?? []) {
      await new Promise((resolve) => setTimeout(resolve, event.event === "sources" ? 250 : 320));
      if (signal.aborted) return;
      yield event;
    }
    return;
  }
  const response = await fetch("/api/ask", {
    method: "POST", headers: await authorised(reader), body: JSON.stringify({ question }), signal,
  });
  if (!response.ok || !response.body) throw new Error(`The server answered ${response.status}.`);
  const stream = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { done, value } = await stream.read();
    if (done) return;
    buffer += value;
    for (let cut = buffer.indexOf("\n\n"); cut >= 0; cut = buffer.indexOf("\n\n")) {
      const [name, data] = buffer.slice(0, cut).split("\n");
      buffer = buffer.slice(cut + 2);
      yield { event: name!.slice(7), data: JSON.parse(data!.slice(6)) } as ServerEvent;
    }
  }
}
