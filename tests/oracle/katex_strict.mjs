// KaTeX strict check of LaTeX strings: reads a JSON array of them on stdin and writes
// a JSON array of the same length: null where KaTeX renders the string, else its error message.
// strict "error" and throwOnError true: any transgression of LaTeX faithfulness is an error.
import katex from "katex";

const chunks = [];
for await (const chunk of process.stdin) {
  chunks.push(chunk);
}
const sources = JSON.parse(Buffer.concat(chunks).toString("utf8"));
const verdicts = sources.map((source) => {
  try {
    katex.renderToString(source, { strict: "error", throwOnError: true, displayMode: true });
    return null;
  } catch (error) {
    return String(error.message);
  }
});
process.stdout.write(JSON.stringify(verdicts));
