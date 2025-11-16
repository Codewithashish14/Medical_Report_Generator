const fileInput = document.getElementById("fileInput");
const uploadBtn = document.getElementById("uploadBtn");
const preview = document.getElementById("preview");
const result = document.getElementById("result");

if (fileInput) {
  fileInput.addEventListener("change", () => {
    const f = fileInput.files[0];
    if (!f) return;
    const img = new Image();
    img.src = URL.createObjectURL(f);
    img.onload = () => {
      preview.innerHTML = "";
      preview.appendChild(img);
    };
  });
}

if (uploadBtn) {
  uploadBtn.addEventListener("click", async () => {
    const f = fileInput.files[0];
    if (!f) {
      alert("Select an image first");
      return;
    }

    const fd = new FormData();
    fd.append("file", f);

    result.innerHTML = "<em>Uploading & analyzing — please wait...</em>";

    try {
      const res = await fetch("/predict", { method: "POST", body: fd });
      if (res.status === 401) {
        // Not logged in — prompt user
        result.innerHTML = '<div class="error">You must log in to analyze images. <a href="/login">Login</a></div>';
        return;
      }
      if (!res.ok) {
        const text = await res.text();
        result.innerHTML = '<div class="error">Server error: ' + text + '</div>';
        return;
      }
      const json = await res.json();

      // Show readable JSON + nicer UI
      let html = "<h3>Result</h3>";
      html += "<pre>" + JSON.stringify({
        prediction: json.prediction,
        probabilities: json.probabilities,
        record_id: json.record_id
      }, null, 2) + "</pre>";

      html += "<h4>Report</h4><div class='report'>" + (json.report || "No report returned") + "</div>";

      result.innerHTML = html;

      // attach gradcam if present
      if (json.gradcam) {
        const cam = new Image();
        cam.src = "data:image/png;base64," + json.gradcam;
        cam.style.marginTop = "12px";
        cam.style.maxWidth = "420px";
        result.appendChild(cam);
      }

    } catch (err) {
      result.innerHTML = '<div class="error">Request failed: ' + String(err) + '</div>';
    }
  });
}
