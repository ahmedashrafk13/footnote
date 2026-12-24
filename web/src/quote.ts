/** Locate a verified quote in the original text, using the same folding as the server. */

const FOLD: Record<string, string> = {
  "’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "\u00a0": " ",
};

function fold(text: string): { folded: string; origin: number[] } {
  let folded = "";
  const origin: number[] = [];
  for (let i = 0; i < text.length; i++) {
    let char = (FOLD[text[i]!] ?? text[i]!).toLowerCase();
    if (/\s/.test(char)) {
      if (folded.endsWith(" ") || folded === "") continue;
      char = " ";
    }
    folded += char;
    for (let n = 0; n < char.length; n++) origin.push(i);
  }
  return { folded, origin };
}

export type Piece = { text: string; quoted: boolean };

export function markQuotes(body: string, quotes: string[]): Piece[] {
  const { folded, origin } = fold(body);
  const quoted = new Array<boolean>(body.length).fill(false);
  for (const quote of quotes) {
    const needle = fold(quote).folded.trim().replace(/^[ .…]+|[ .…]+$/g, "");
    const at = needle ? folded.indexOf(needle) : -1;
    if (at < 0) continue;
    const end = origin[at + needle.length - 1]!;
    for (let i = origin[at]!; i <= end; i++) quoted[i] = true;
  }
  const pieces: Piece[] = [];
  for (let i = 0; i < body.length; i++) {
    const last = pieces.at(-1);
    if (last && last.quoted === quoted[i]) last.text += body[i];
    else pieces.push({ text: body[i]!, quoted: quoted[i]! });
  }
  return pieces;
}
