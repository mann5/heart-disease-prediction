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

function fillForm(values) {
  for (const [name, value] of Object.entries(values)) form.elements[name].value = value;
}

function readForm() {
  const data = {};
  for (const el of form.querySelectorAll("input, select")) {
    data[el.name] = FLOAT_FIELDS.has(el.name) ? parseFloat(el.value) : parseInt(el.value, 10);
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
  document.getElementById("disclaimer").textContent = r.disclaimer;
}

// Turn FastAPI/Pydantic 422 errors into readable lines.
function formatApiError(body) {
  if (Array.isArray(body.detail)) {
    return body.detail.map((d) => `${d.loc[d.loc.length - 1]}: ${d.msg}`).join("\n");
  }
  return body.detail || "Something went wrong.";
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  showError("");
  if (!form.checkValidity()) {
    form.reportValidity();
    return;
  }
  submitBtn.disabled = true;
  submitBtn.textContent = "Estimating…";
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
    showError(err.message);
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Estimate risk";
  }
});

document.querySelectorAll("[data-preset]").forEach((btn) =>
  btn.addEventListener("click", () => fillForm(PRESETS[btn.dataset.preset]))
);

async function loadStats() {
  try {
    const info = await (await fetch("/model-info")).json();
    const m = info.metrics;
    const stats = [
      [m.roc_auc?.toFixed(3), "Test ROC-AUC"],
      [`${m.cv_roc_auc_mean?.toFixed(3)} ± ${m.cv_roc_auc_std?.toFixed(3)}`, "5-fold CV ROC-AUC"],
      [`${(m.accuracy * 100).toFixed(1)}%`, "Test accuracy"],
      [info.training_data.rows, "Training patients"],
    ];
    document.getElementById("stats").innerHTML = stats
      .map(([v, k]) => `<div class="stat"><b>${v}</b><span>${k}</span></div>`)
      .join("");
  } catch {
    /* stats are optional; the form still works */
  }
}

fillForm(PRESETS.low);
loadStats();
