import { type FormEvent, useEffect, useRef, useState } from "react";
import {
  type Citation, type Reader, RECORDED, type Source, ask, loadRecording, readable, readers,
} from "./api";
import { markQuotes } from "./quote";

const SUGGESTED = [
  "Can I start accepting payments while my account is still being verified?",
  "How do I connect a domain I bought somewhere else?",
  "How do I stop my collection data from being visible to visitors?",
];

type Claim = { text: string; citations: Citation[] };
type State = {
  phase: "idle" | "searching" | "writing" | "done";
  sources: Source[]; claims: Claim[]; withheld: number;
  refusal?: string; missing?: string; error?: string; searchMs?: number;
};
const EMPTY: State = { phase: "idle", sources: [], claims: [], withheld: 0 };

export function App() {
  const [people, setPeople] = useState<Reader[]>([]);
  const [reader, setReader] = useState("");
  const [count, setCount] = useState<number>();
  const [suggested, setSuggested] = useState(SUGGESTED);
  const [draft, setDraft] = useState("");
  const [asked, setAsked] = useState("");
  const [state, setState] = useState<State>(EMPTY);
  const [active, setActive] = useState<number>();
  const [failure, setFailure] = useState("");
  const running = useRef<AbortController>(null);

  useEffect(() => {
    readers().then((found) => {
      setPeople(found);
      setReader(found[0]?.id ?? "");
    }, () => setFailure("The Footnote server is not reachable. Start it with: footnote serve"));
    if (RECORDED) loadRecording().then((r) => setSuggested(r.questions));
  }, []);

  useEffect(() => {
    if (!reader) return;
    let current = true;
    readable(reader).then((n) => current && setCount(n), () => current && setCount(undefined));
    return () => { current = false; };
  }, [reader]);

  async function run(question: string, as: string) {
    running.current?.abort();
    const control = new AbortController();
    running.current = control;
    setAsked(question);
    setDraft(question);
    setActive(undefined);
    let next: State = { ...EMPTY, phase: "searching" };
    setState(next);
    try {
      for await (const message of ask(as, question, control.signal)) {
        if (control.signal.aborted) return;
        switch (message.event) {
          case "sources": {
            const ms = Object.values(message.data.timings_ms).reduce((a, b) => a + b, 0);
            next = { ...next, phase: "writing", sources: message.data.sources, searchMs: Math.round(ms) };
            break;
          }
          case "claim": next = { ...next, claims: [...next.claims, message.data] }; break;
          case "withheld": next = { ...next, withheld: message.data.count }; break;
          case "refusal": next = { ...next, refusal: message.data.reason }; break;
          case "missing": next = { ...next, missing: message.data.text }; break;
          case "error": next = { ...next, error: message.data.message }; break;
          case "done": next = { ...next, phase: "done" }; break;
        }
        setState(next);
      }
      setState({ ...next, phase: "done" });
    } catch (error) {
      if (control.signal.aborted) return;
      setState({ ...next, phase: "done", error: (error as Error).message });
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    if (draft.trim().length >= 3) void run(draft.trim(), reader);
  }

  function change(id: string) {
    setReader(id);
    if (asked) void run(asked, id);
  }

  const person = people.find((p) => p.id === reader);
  // Notes are numbered in reading order, not in the order the search returned them.
  const order = [...new Set(state.claims.flatMap((c) => c.citations.map((x) => x.source)))];
  const note = (source: number) => order.indexOf(source) + 1;
  const busy = state.phase === "searching" || state.phase === "writing";

  const questions = (
    <ul className="suggested">
      {suggested.filter((q) => q !== asked).map((q) => (
        <li key={q}>
          <button onClick={() => { window.scrollTo(0, 0); void run(q, reader); }} disabled={!reader}>{q}</button>
        </li>
      ))}
    </ul>
  );

  return (
    <>
      <header>
        <p className="mark">Footnote</p>
        <fieldset disabled={!people.length}>
          <legend>Reading as</legend>
          {people.map((p) => (
            <label key={p.id}>
              <input type="radio" name="reader" checked={p.id === reader} onChange={() => change(p.id)} />
              <span>{p.name}</span>
            </label>
          ))}
        </fieldset>
      </header>

      <main>
        {failure && <p className="problem" role="alert">{failure}</p>}
        <form onSubmit={submit}>
          <label htmlFor="question">Ask the help centre</label>
          <div className="ask">
            <input
              id="question" value={draft} maxLength={1000} autoComplete="off" readOnly={RECORDED}
              onChange={(e) => setDraft(e.target.value)}
              placeholder={RECORDED ? "Pick a question below" : "How long do refunds take?"}
            />
            <button disabled={!reader || draft.trim().length < 3}>Ask</button>
          </div>
          {person && (
            <p className="access">
              {person.name} can open {count?.toLocaleString("en") ?? "…"} articles: {person.groups.join(", ")}.
            </p>
          )}
        </form>

        {!asked && (
          <section className="start">
            <h1>Every sentence has a source you can read.</h1>
            <p>
              Ask a question, then switch the reader at the top. The same question gets a different
              answer, or none, depending on what that person is allowed to open.
            </p>
          </section>
        )}
        {!asked && questions}

        {asked && (
          <div className="page">
            <article aria-live="polite" aria-busy={busy}>
              <h1>{asked}</h1>
              {state.phase === "searching" && <p className="quiet">Searching what {person?.name} can open…</p>}
              {state.claims.length > 0 && (
                <p className="answer">
                  {state.claims.map((claim, i) => (
                    <span key={i} className="claim">
                      {claim.text}
                      {[...new Set(claim.citations.map((c) => c.source))].map((source) => (
                        <a
                          key={source} href={`#note-${note(source)}`}
                          className={active === source ? "ref on" : "ref"}
                          aria-label={`Source ${note(source)}`}
                          onMouseEnter={() => setActive(source)} onFocus={() => setActive(source)}
                        >{note(source)}</a>
                      ))}{" "}
                    </span>
                  ))}
                </p>
              )}
              {state.refusal && (
                <div className="refusal">
                  <h2>No answer from these documents</h2>
                  <p>{state.refusal}</p>
                </div>
              )}
              {state.missing && <p className="aside">Not covered: {state.missing}</p>}
              {state.withheld > 0 && (
                <p className="aside">
                  {state.withheld === 1 ? "1 drafted sentence was" : `${state.withheld} drafted sentences were`}{" "}
                  held back because its quote is not in any source.
                </p>
              )}
              {state.error && <p className="problem" role="alert">{state.error}</p>}
              {state.phase === "writing" && <p className="quiet">Checking quotes…</p>}
              {state.phase === "done" && !state.error && (
                <p className="quiet">
                  {state.sources.length} passages considered
                  {state.searchMs !== undefined && `, found in ${(state.searchMs / 1000).toFixed(1)} s`}.
                </p>
              )}
            </article>

            <aside aria-label="Sources">
              {order.map((number) => {
                const source = state.sources[number - 1];
                if (!source) return null;
                const quotes = state.claims.flatMap((c) => c.citations)
                  .filter((c) => c.source === number).map((c) => c.quote);
                return (
                  <Note
                    key={number} number={note(number)} source={source} quotes={quotes}
                    on={active === number} onEnter={() => setActive(number)}
                  />
                );
              })}
            </aside>
          </div>
        )}
        {asked && RECORDED && (
          <section className="more">
            <h2>Other questions</h2>
            {questions}
          </section>
        )}
      </main>
      <footer>
        {RECORDED && "This page replays answers recorded from a real run. "}
        Articles are from the public WixQA dataset; the people and their permissions are invented.{" "}
        <a href="https://github.com/ahmedashrafk13/footnote">Source code</a>
      </footer>
    </>
  );
}

function Note(props: {
  number: number; source: Source; quotes: string[]; on: boolean; onEnter: () => void;
}) {
  const { number, source, quotes, on, onEnter } = props;
  const section = source.heading.split(" > ").slice(1).join(" > ");
  return (
    <section id={`note-${number}`} className={on ? "note on" : "note"} onMouseEnter={onEnter}>
      <span className="number" aria-hidden="true">{number}</span>
      <h2><a href={source.url} target="_blank" rel="noreferrer">{source.title}</a></h2>
      {section && <p className="section">{section}</p>}
      <blockquote>
        {markQuotes(source.body, quotes).map((piece, i) =>
          piece.quoted ? <mark key={i}>{piece.text}</mark> : <span key={i}>{piece.text}</span>)}
      </blockquote>
    </section>
  );
}
