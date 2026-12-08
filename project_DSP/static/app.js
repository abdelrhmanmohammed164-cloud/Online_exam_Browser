// Shared helpers for the camera pages (login and registration).

// Width of the frame sent to the server. The face boxes come back in this size.
const SEND_WIDTH = 640;

// Ask the browser for the front camera and show it in the <video> element.
async function startCamera(video) {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
    audio: false,
  });
  video.srcObject = stream;
  await video.play();
  return stream;
}

function stopCamera(video) {
  if (video.srcObject) video.srcObject.getTracks().forEach(t => t.stop());
}

// Copy the current video frame into a hidden canvas (640 px wide) and encode it as JPEG.
function grabJpeg(video, canvas) {
  canvas.width = SEND_WIDTH;
  canvas.height = Math.round(SEND_WIDTH * video.videoHeight / video.videoWidth);
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  return new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", 0.85));
}

// Send one frame to the server and return its JSON answer.
async function postFrame(url, blob) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "image/jpeg" }, body: blob });
  return r.json();
}

// Draw the face boxes on top of the video. The video is shown mirrored (like a mirror),
// so the x position is flipped too.
function drawFaces(overlay, video, faces, forceColor) {
  const w = overlay.clientWidth, h = overlay.clientHeight;
  overlay.width = w;
  overlay.height = h;
  const ctx = overlay.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  if (!video.videoWidth) return;
  // The video fills the box with "object-fit: cover", so part of it may be cropped.
  // k converts server coordinates (640 wide) to screen pixels; offX/offY is the crop.
  const cover = Math.max(w / video.videoWidth, h / video.videoHeight);
  const k = (video.videoWidth / SEND_WIDTH) * cover;
  const offX = (w - video.videoWidth * cover) / 2;
  const offY = (h - video.videoHeight * cover) / 2;
  ctx.lineWidth = 3;
  ctx.font = "600 15px -apple-system, system-ui, sans-serif";
  for (const f of faces) {
    const [bx, by, bw, bh] = f.box.map(v => v * k);
    const left = w - (offX + bx) - bw;                        // mirror
    const y = offY + by;
    const color = forceColor || (f.known ? "#3fae7a" : "#d65a62");
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.roundRect(left, y, bw, bh, 10);
    ctx.stroke();
    if (f.name) {
      const label = f.known ? f.name : "Unknown";
      const tw = ctx.measureText(label).width + 16;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.roundRect(left, y - 28, tw, 24, 6);
      ctx.fill();
      ctx.fillStyle = "white";
      ctx.fillText(label, left + 8, y - 11);
    }
  }
}

// Small message box at the bottom of the page.
function alertBox(text, good) {
  const box = document.createElement("div");
  box.className = `toast ${good ? "good" : "bad"}`;
  box.textContent = text;
  document.body.appendChild(box);
  setTimeout(() => box.remove(), 3500);
}

// Show a notice while the model is being retrained in the background.
function watchModel(el) {
  const check = async () => {
    const s = await fetch("/api/status").then(r => r.json()).catch(() => null);
    if (s && s.training) {
      el.textContent = s.message;
      el.classList.remove("hidden");
    } else {
      el.classList.add("hidden");
    }
    setTimeout(check, 2000);
  };
  check();
}

// Wait until the background training is finished, then call done().
function waitForModel(done) {
  const check = async () => {
    const s = await fetch("/api/status").then(r => r.json()).catch(() => null);
    if (s && !s.training) return done();
    setTimeout(check, 1000);
  };
  setTimeout(check, 1500);
}
