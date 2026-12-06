const byId = (id) => document.getElementById(id);
const dropzone = byId("dropzone");
const input = byId("file-input");
const video = byId("camera-video");
const summary = byId("summary-text");
byId("knn-percent").title = "Proporsi suara tetangga KNN";
byId("svm-percent").title = "Skor relatif SVM dari normalisasi margin keputusan";
let stream;
let current;
let previewUrl;
let cameraAttempt = 0;

function send(type, fields = {}) {
  window.parent.postMessage({isStreamlitMessage: true, type, ...fields}, "*");
}

function stopCamera() {
  cameraAttempt++;
  stream?.getTracks().forEach(track => track.stop());
  stream = null;
  video.srcObject = null;
}

function show(mode) {
  for (const state of ["preview", "empty", "camera"]) {
    byId(state + "-state").classList.toggle("hidden", state !== mode);
  }
}

function render(result) {
  for (const model of ["knn", "svm"]) {
    const entry = result?.[model];
    const percent = entry ? (entry[1] * 100).toFixed(1) + "%" : "—";
    byId(model + "-class").textContent = entry?.[0] ?? "Belum ada prediksi";
    byId(model + "-percent").textContent = percent;
    byId(model + "-mini").textContent = percent;
    const bar = byId(model + "-bar");
    bar.style.width = entry ? percent : "0%";
    bar.parentElement.setAttribute("aria-valuenow", entry ? entry[1] * 100 : 0);
  }
  const agreement = byId("agreement-pill");
  agreement.hidden = !result?.knn || result.knn[0] !== result.svm[0];
  summary.textContent = result?.error ?? (result?.knn
    ? (agreement.hidden ? "Prediksi kedua model berbeda." : "Kedua model memprediksi " + result.knn[0] + ".")
    : "Unggah atau ambil gambar batik untuk melihat perbandingan.");
}

function classify(file) {
  stopCamera();
  const id = crypto.randomUUID();
  current = id;
  if (file.size > 15 * 1024 * 1024) {
    render({error: "Ukuran gambar melebihi 15 MB."});
    return;
  }
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  byId("preview-img").src = previewUrl;
  byId("file-label").textContent = file.name;
  show("preview");
  render({error: "Memproses gambar…"});
  const reader = new FileReader();
  reader.onload = () => {
    if (current === id) send("streamlit:setComponentValue", {
      dataType: "json", value: {id, image: reader.result.split(",")[1]}
    });
  };
  reader.onerror = () => {
    if (current === id) render({error: "File gambar gagal dibaca."});
  };
  reader.readAsDataURL(file);
}

byId("choose-file-btn").onclick = () => input.click();
input.onchange = () => { if (input.files[0]) classify(input.files[0]); };
dropzone.ondragover = event => {
  event.preventDefault();
  dropzone.classList.add("border-light-primary");
};
dropzone.ondragleave = () => dropzone.classList.remove("border-light-primary");
dropzone.ondrop = event => {
  event.preventDefault();
  dropzone.classList.remove("border-light-primary");
  if (event.dataTransfer.files[0]) classify(event.dataTransfer.files[0]);
};
byId("clear-btn").onclick = () => {
  stopCamera();
  current = null;
  input.value = "";
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  show("empty");
  render();
};
byId("open-camera-btn").onclick = async () => {
  stopCamera();
  const attempt = cameraAttempt;
  show("camera");
  byId("camera-fallback").classList.add("hidden");
  try {
    const opened = await navigator.mediaDevices.getUserMedia({video: {facingMode: "environment"}});
    if (attempt !== cameraAttempt) {
      opened.getTracks().forEach(track => track.stop());
      return;
    }
    stream = opened;
    video.srcObject = stream;
  } catch {
    if (attempt === cameraAttempt) byId("camera-fallback").classList.remove("hidden");
  }
};
byId("close-camera-btn").onclick = () => {
  stopCamera();
  show(previewUrl ? "preview" : "empty");
};
byId("capture-btn").onclick = () => {
  if (!video.videoWidth) return;
  const canvas = byId("capture-canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob(blob => {
    if (blob) classify(new File([blob], "kamera_batik.jpg", {type: "image/jpeg"}));
  }, "image/jpeg", 0.95);
};

window.addEventListener("message", event => {
  if (event.source !== window.parent || event.data?.type !== "streamlit:render") return;
  const result = event.data.args?.result;
  if (result && result.id === current) render(result);
});
window.addEventListener("pagehide", stopCamera);
new ResizeObserver(() => send("streamlit:setFrameHeight", {
  height: Math.ceil(document.body.getBoundingClientRect().height)
})).observe(document.body);
send("streamlit:componentReady", {apiVersion: 1});
render();
