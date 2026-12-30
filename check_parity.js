// Compares the JavaScript model in index.html with scikit-learn.  Run: node check_parity.js
const html = require("fs").readFileSync("index.html", "utf8");
const M = JSON.parse(html.match(/<script id="model" type="application\/json">(.*?)<\/script>/s)[1]);
const predict = new Function("M", html.match(/^function predict.*$/m)[0] + ";return predict")(M);
let worst = 0, flips = 0;
for (const d of M.test) {
  const p = predict(d.slice(0, 4));
  worst = Math.max(worst, Math.abs(p - d[5]));
  if ((p > 0.5) !== (d[5] > 0.5)) flips++;
}
console.log({ samples: M.test.length, maxDifference: worst, differentDecisions: flips });
