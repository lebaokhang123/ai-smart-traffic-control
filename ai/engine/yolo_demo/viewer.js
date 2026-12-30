"use strict";

const el = id => document.getElementById(id);
const video = el("video"), view = el("view"), ctx = view.getContext("2d");
const classes = ["motorcycle", "car", "bus", "truck"];
const colors = ["#4ef0a3", "#5dc8ff", "#ffe16e", "#ff91d6"];
const dirs = ["north", "east", "south", "west"];
const dirLabels = ["Bắc", "Đông", "Nam", "Tây"];
const maxAge = 3000;
let model, asset = null, url = null, roi = null, pending = null, observed = null;
let generation = 0, frameId = 0, lastTime = -1, callback = null, samples = [];

function rows(parent, labels, values) {
  parent.replaceChildren(...labels.map((label, i) => {
    const row = document.createElement("div"), name = document.createElement("dt"), value = document.createElement("dd");
    name.textContent = label;
    value.textContent = values[i];
    row.append(name, value);
    return row;
  }));
}

function status(message, state = "") {
  el("status").textContent = message;
  el("status").dataset.state = state;
}

function directionValues(data) {
  if (!data) return dirs.map(() => "—");
  const counts = Object.fromEntries(dirs.map(direction => [direction, 0]));
  for (const {xyxy: [x1, , x2, y2]} of data.detections) {
    const point = [(x1 + x2) / (2 * data.width), y2 / data.height];
    const match = dirs.find(direction => roi?.directions[direction] && inside(point, roi.directions[direction].polygon));
    if (match) counts[match] += 1;
  }
  return dirs.map(direction => {
    const region = roi?.directions[direction];
    if (!region) return "— · unavailable";
    const count = counts[direction];
    if (!region.capacity) return count + " · uncalibrated";
    const ratio = Math.min(count / region.capacity, 1);
    return count + " · " + (ratio < .30 ? "low" : ratio < .70 ? "medium" : "high");
  });
}

function inside([x, y], polygon) {
  let hit = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const [a, b] = polygon[j], [c, d] = polygon[i];
    const edge = (x - a) * (d - b) - (y - b) * (c - a);
    if (Math.abs(edge) < 1.e-9 && x >= Math.min(a,c) && x <= Math.max(a,c) && y >= Math.min(b,d) && y <= Math.max(b,d)) return true;
    if ((b > y) !== (d > y) && x < (c - a) * (y - b) / (d - b) + a) hit = !hit;
  }
  return hit;
}

function updatePanel(data = null) {
  el("total").textContent = data ? data.count : "—";
  rows(el("counts"), classes, classes.map(name => data ? data.counts[name] : "—"));
  rows(el("directions"), dirLabels, directionValues(data));
  el("frame").textContent = data ? "Khung hình " + data.frame_id : "Khung hình —";
  el("onnx").textContent = data ? data.detector_ms.toFixed(1) + " ms" : "—";
  el("latency").textContent = data ? data.roundtrip.toFixed(1) + " ms" : "—";
  el("fps").textContent = data && samples.length ? (1000*samples.length/samples.reduce((a,b) => a+b,0)).toFixed(2) : "—";
}

function render(frame, data) {
  view.hidden = false;
  el("placeholder").hidden = true;
  view.width = frame.width;
  view.height = frame.height;
  ctx.drawImage(frame, 0, 0);
  const width = frame.width, height = frame.height;
  ctx.font = Math.max(14, Math.round(width / 95)) + "px sans-serif";
  ctx.lineWidth = Math.max(2, width/600);
  for (const [i, dir] of dirs.entries()) {
    const polygon = roi?.directions[dir]?.polygon;
    if (!polygon) continue;
    ctx.strokeStyle = colors[i];
    ctx.setLineDash([12,8]);
    ctx.beginPath();
    polygon.forEach(([x,y], n) => n ? ctx.lineTo(x*width,y*height) : ctx.moveTo(x*width,y*height));
    ctx.closePath(); ctx.stroke(); ctx.setLineDash([]);
  }
  for (const det of data?.detections ?? []) {
    const [x, y, x2, y2] = det.xyxy;
    const label = det.label + " " + det.score.toFixed(2);
    ctx.strokeStyle = colors[det.class_id];
    ctx.strokeRect(x, y, x2 - x, y2 - y);
    const size = Math.max(19, Math.round(width/92)), labelWidth = ctx.measureText(label).width + 9;
    const left = Math.min(x, Math.max(0, width - labelWidth));
    const top = Math.max(0, y - size);
    ctx.fillStyle = colors[det.class_id]; ctx.fillRect(left, top, labelWidth, size);
    ctx.fillStyle = "#101318"; ctx.fillText(label, left + 4, top + size - 5);
  }
}

function controls() {
  el("play").disabled = asset !== "video" || video.readyState < 2 || !video.paused;
  el("pause").disabled = asset !== "video" || video.paused;
  el("stop").disabled = asset !== "video";
}

function cancelLoop() {
  generation += 1;
  if (callback !== null && video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(callback);
  callback = null;
}

function invalidate(message, state = "") {
  if (observed) render(observed.frame, null);
  observed = null;
  samples = [];
  updatePanel();
  status(message, state);
}

function capture(media, w, h) {
  if (!w || !h || w*h > 16_000_000) throw Error("Khung hình vượt giới hạn 16 megapixel hoặc không hợp lệ.");
  const frame = document.createElement("canvas");
  frame.width = w; frame.height = h;
  frame.getContext("2d").drawImage(media,0,0);
  return frame;
}

function submit(frame, lease) {
  const id = ++frameId, start = performance.now();
  pending = (async () => {
    try {
      if (!model?.ready) throw Error(model?.reason || "Chưa xác nhận trạng thái ONNX.");
      const body = await new Promise(resolve => frame.toBlob(resolve, "image/png"));
      if (!body) throw Error("Không mã hóa được frame.");
      const response = await fetch("/api/detect", {method:"POST", headers:{"content-type":"image/png","x-frame-id":String(id)}, body});
      const data = await response.json();
      if (lease !== generation) return;
      if (!response.ok) throw Error(data.error || "CPU không xử lý được frame.");
      if (data.frame_id !== id || data.width !== frame.width || data.height !== frame.height) throw Error("Phản hồi không khớp frame.");
      data.roundtrip = performance.now() - start;
      if (data.roundtrip >= maxAge) {
        render(frame, null);
        observed = null; samples = []; updatePanel();
        status("Quan sát hết hạn · stale", "stale");
        return;
      }
      observed = { frame, data, start };
      samples.push(data.roundtrip);
      if (samples.length > 20) samples.shift();
      render(frame,data);
      updatePanel(data);
      status("Đã nhận diện · số xe hiện diện");
    } catch (error) {
      if (lease !== generation) return;
      video.pause();
      render(frame,null);
      invalidate(error.message,"error");
      controls();
    }
  })();
  return pending.finally(() => { pending = null; });
}

function next(lease) {
  if (lease !== generation || video.paused || video.ended || callback !== null) return;
  callback = video.requestVideoFrameCallback(async (_, meta) => {
    callback = null;
    if (lease !== generation || video.paused || video.ended) return;
    if (meta.mediaTime > lastTime && !pending) {
      lastTime = meta.mediaTime;
      try {
        await submit(capture(video, video.videoWidth, video.videoHeight),lease);
      } catch (error) {
        video.pause(); invalidate(error.message,"error"); controls();
      }
    }
    next(lease);
  });
}

function reset() {
  cancelLoop();
  video.pause();
  video.removeAttribute("src"); video.load();
  if (url) URL.revokeObjectURL(url);
  url = null; asset = null; lastTime = -1; observed = null; samples = [];
  view.hidden = true;
  el("placeholder").hidden = false;
  el("media").value = "";
  el("filename").textContent = "Chưa chọn tệp";
  status("Chưa có quan sát"); updatePanel(); controls();
}

el("media").addEventListener("change", async event => {
  const file = event.target.files[0];
  if (!file) return;
  reset();
  const lease = generation;
  if (!file.type.startsWith("image/") && !file.type.startsWith("video/")) {
    invalidate("Tệp không phải ảnh hoặc video được hỗ trợ.", "error"); return;
  }
  url = URL.createObjectURL(file);
  el("filename").textContent = file.name;
  status("Đang mở tệp…");
  try {
    if (file.type.startsWith("video/")) {
      if (!video.requestVideoFrameCallback) throw Error("Trình duyệt này thiếu requestVideoFrameCallback.");
      asset = "video";
      video.src = url;
    } else {
      asset = "image";
      const img = new Image();
      img.src = url;
      await img.decode();
      if (lease !== generation) return;
      const frame = capture(img,img.naturalWidth,img.naturalHeight);
      render(frame,null);
      if (pending) await pending;
      if (lease === generation) await submit(frame,lease);
    }
  } catch (error) {
    if (lease === generation) invalidate(error.message,"error");
  }
});
video.addEventListener("loadeddata", () => {
  if (asset !== "video") return;
  try {
    render(capture(video,video.videoWidth,video.videoHeight),null);
    status("Video đã mở. Bấm Phát để nhận diện."); controls();
  } catch (error) { invalidate(error.message,"error"); }
});
video.addEventListener("error", () => {
  if (asset === "video") { invalidate("Không giải mã được video. Thử MP4 H.264 hoặc WebM.", "error"); controls(); }
});
video.addEventListener("ended", () => { cancelLoop(); invalidate("Video đã kết thúc"); controls(); });
video.addEventListener("seeked", () => {
  if (asset === "video" && video.paused && video.currentTime === 0) {
    render(capture(video, video.videoWidth, video.videoHeight), null);
  }
});
el("play").onclick = async () => {
  if (asset !== "video") return;
  if (!model?.ready) { status(model?.reason ?? "ONNX chưa sẵn sàng.","error"); return; }
  const lease = ++generation;
  if (video.ended) { video.currentTime = 0; lastTime = -1; }
  try {
    if (pending) await pending;
    if (lease !== generation) return;
    await video.play();
    if (lease !== generation) return;
    controls(); next(lease);
  } catch (error) {
    if (lease === generation) { invalidate(error.message,"error"); controls(); }
  }
};
el("pause").onclick = () => { cancelLoop(); video.pause(); status("Tạm dừng"); controls(); };
el("stop").onclick = () => { cancelLoop(); video.pause(); video.currentTime = 0; lastTime = -1; invalidate("Đã dừng"); controls(); };
el("reset").onclick = reset;

function applyRoi(value) {
  roi = value;
  el("roi-state").textContent = roi ? "ROI " + roi.version + " · hướng theo sơ đồ camera" : "Chưa gán ROI cho camera.";
  if (observed) { render(observed.frame,observed.data); updatePanel(observed.data); }
  else updatePanel();
}
el("roi").addEventListener("change", async event => {
  try {
    const file = event.target.files[0];
    if (!file) return;
    if (file.size > 64*1024) throw Error("Cấu hình ROI vượt giới hạn 64 KiB.");
    const data = JSON.parse(await file.text());
    if (!data.version || typeof data.version !== "string" || !data.directions ||
        typeof data.directions !== "object" || Array.isArray(data.directions)) throw Error("ROI cần version và directions.");
    for (const [name, region] of Object.entries(data.directions)) {
      if (!dirs.includes(name) || !Array.isArray(region?.polygon) || region.polygon.length < 3 ||
          region.polygon.some(pt => !Array.isArray(pt) || pt.length !== 2 || pt.some(x => !Number.isFinite(x) || x < 0 || x > 1)) ||
          (region.capacity != null && (!Number.isInteger(region.capacity) || region.capacity <= 0)))
        throw Error("ROI cần đa giác chuẩn hóa và capacity nguyên dương hoặc null.");
    }
    applyRoi(data);
  } catch (error) { el("roi-state").textContent = error.message; }
  finally { el("roi").value = ""; }
});
el("clear-roi").onclick = () => applyRoi(null);

setInterval(() => {
  if (observed && performance.now() - observed.start >= maxAge) invalidate("Quan sát hết hạn · stale","stale");
},250);
fetch("/api/status").then(response => response.json()).then(data => {
  model = data;
  el("model").textContent = data.ready ? "ONNX · CPU · " + data.threads + " luồng" : data.reason;
}).catch(() => { el("model").textContent = "Dịch vụ local chưa phản hồi"; });
updatePanel();
