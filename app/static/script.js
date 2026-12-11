// CardioRisk frontend: loads model stats, sends the form to POST /predict, shows the result.
const form = document.getElementById("patient-form");
const errorBox = document.getElementById("error");
const submitBtn = document.getElementById("submit");

// Real patients from data/heart.csv (rows 7, 51 and 174).
const PRESETS = {
  low:    { age: 44, sex: 1, cp: 1, trestbps: 120, chol: 263, fbs: 0, restecg: 1, thalach: 173, exang: 0, oldpeak: 0.0, slope: 2, ca: 0, thal: 3 },
  medium: { age: 66, sex: 1, cp: 0, trestbps: 120, chol: 302, fbs: 0, restecg: 0, thalach: 151, exang: 0, oldpeak: 0.4, slope: 1, ca: 0, thal: 2 },
  high:   { age: 60, sex: 1, cp: 0, trestbps: 130, chol: 206, fbs: 0, restecg: 0, thalach: 132, exang: 1, oldpeak: 2.4, slope: 1, ca: 2, thal: 3 },
};
const FLOAT_FIELDS = new Set(["oldpeak"]);
const ADVICE = {
  Low: "The model sees few warning signs in these values. A low score does not rule out heart disease.",
  Medium: "Borderline result. Patients in this band should be reviewed by a clinician rather than reassured.",
  High: "Several strong warning signs. In a real setting this would call for prompt clinical evaluation.",
};

const el = (tag, text, cls) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
};

function fillForm(values) {
  for (const [name, value] of Object.entries(values)) form.elements[name].value = value;
}

function readForm() {
  const data = {};
  for (const field of form.querySelectorAll("input, select")) {
    data[field.name] = FLOAT_FIELDS.has(field.name) ? parseFloat(field.value) : parseInt(field.value, 10);
  }
  return data;
}

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = !message;
}

function showResult(r) {
  document.getElementById("result-empty").hidden = true;
  document.getElementById("result-body").hidden = false;
  const badge = document.getElementById("badge");
  badge.textContent = `${r.risk_category} risk`;
  badge.className = `badge ${r.risk_category}`;
  document.getElementById("prob").textContent = `${(r.probability * 100).toFixed(1)}%`;
  document.getElementById("needle").style.left = `${r.probability * 100}%`;
  document.getElementById("label").textContent = r.label;
  document.getElementById("advice").textContent = ADVICE[r.risk_category];
  document.getElementById("disclaimer").textContent = r.disclaimer;
  showFactors(r.explanation, r.probability);
  if (window.innerWidth < 860) document.getElementById("result").scrollIntoView({ behavior: "smooth" });
}

// Diverging bars: red = pushed the estimate up, green = pulled it down.
function showFactors(ex, probability) {
  document.getElementById("why-base").textContent =
    `Starting point: ${(ex.base_value * 100).toFixed(0)}% (the average across training patients).`;
  // The 13 contributions add up to the probability, so the rest is everything not shown.
  const rest = probability - ex.base_value - ex.top_factors.reduce((sum, f) => sum + f.contribution, 0);
  const rows = [...ex.top_factors, { label: `Other ${13 - ex.top_factors.length} features`, contribution: rest, other: true }];
  const maxAbs = Math.max(...rows.map((f) => Math.abs(f.contribution)), 0.01);
  document.getElementById("factors").replaceChildren(
    ...rows.map((f) => {
      const up = f.contribution > 0;
      const li = el("li", undefined, f.other ? "factor other" : "factor");
      const name = el("span", f.label, "name");
      if (!f.other) name.append(el("small", `= ${f.value}`));
      const track = el("span", undefined, "track");
      const bar = el("span", undefined, `bar ${up ? "up" : "down"}`);
      bar.style.width = `${(Math.abs(f.contribution) / maxAbs) * 50}%`;
      track.append(bar);
      const pts = el("span", `${up ? "+" : "−"}${Math.abs(f.contribution * 100).toFixed(1)}`, `pts ${up ? "up" : "down"}`);
      li.title = `${f.label} ${up ? "raises" : "lowers"} risk`;
      li.append(name, track, pts);
      return li;
    })
  );
}

function resetResult() {
  document.getElementById("result-empty").hidden = false;
  document.getElementById("result-body").hidden = true;
  showError("");
}

// Turn FastAPI/Pydantic 422 errors into readable lines.
function formatApiError(body) {
  if (Array.isArray(body.detail)) {
    return body.detail.map((d) => `${d.loc[d.loc.length - 1]}: ${d.msg}`).join("\n");
  }
  return body.detail || "Something went wrong. Please try again.";
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  showError("");
  if (!form.checkValidity()) {
    form.reportValidity();
    return;
  }
  submitBtn.disabled = true;
  submitBtn.textContent = "Assessing…";
  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(readForm()),
    });
    const body = await res.json();
    if (!res.ok) throw new Error(formatApiError(body));
    showResult(body);
  } catch (err) {
    showError(err.message === "Failed to fetch" ? "Could not reach the server. Please try again." : err.message);
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Assess risk";
  }
});

form.addEventListener("reset", () => setTimeout(resetResult));
document.querySelectorAll("[data-preset]").forEach((btn) =>
  btn.addEventListener("click", () => fillForm(PRESETS[btn.dataset.preset]))
);

const pct = (x) => `${(x * 100).toFixed(1)}%`;

async function loadModelInfo() {
  try {
    const info = await (await fetch("/model-info")).json();
    const m = info.metrics;
    const cv = info.cross_validation;
    const stats = document.getElementById("stats");
    stats.replaceChildren(
      ...[
        [m.roc_auc.toFixed(3), "Test ROC-AUC"],
        [`${m.cv_roc_auc_mean.toFixed(3)} ± ${m.cv_roc_auc_std.toFixed(3)}`, "5-fold CV ROC-AUC"],
        [pct(cv.at_threshold.recall), "CV recall (sensitivity)"],
        [String(info.training_data.rows), "Patients in dataset"],
      ].map(([value, label]) => {
        const box = el("div", undefined, "stat");
        box.append(el("b", value), el("span", label));
        return box;
      })
    );
    const rows = [
      ["ROC-AUC (test)", m.roc_auc.toFixed(3)],
      ["ROC-AUC (5-fold CV)", `${m.cv_roc_auc_mean.toFixed(3)} ± ${m.cv_roc_auc_std.toFixed(3)}`],
      ["Recall (test / CV)", `${pct(m.recall)} / ${pct(cv.at_threshold.recall)}`],
      ["Precision (test / CV)", `${pct(m.precision)} / ${pct(cv.at_threshold.precision)}`],
      ["Accuracy (test / CV)", `${pct(m.accuracy)} / ${pct(cv.at_threshold.accuracy)}`],
      ["Decision threshold", pct(info.decision_threshold)],
    ];
    document.querySelector("#metrics tbody").replaceChildren(
      ...rows.map(([k, v]) => {
        const tr = el("tr");
        tr.append(el("td", k), el("td", v));
        return tr;
      })
    );
  } catch {
    /* stats are optional; the form still works */
  }
}

fillForm(PRESETS.low);
loadModelInfo();
