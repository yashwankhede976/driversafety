const dashboardToken = document.querySelector('meta[name="dashboard-token"]').content;

const elements = {
  start: document.querySelector("#startButton"),
  stop: document.querySelector("#stopButton"),
  liveBadge: document.querySelector("#liveBadge"),
  liveText: document.querySelector("#liveBadge span"),
  alarm: document.querySelector("#alarmOverlay"),
  title: document.querySelector("#statusTitle"),
  message: document.querySelector("#statusMessage"),
  icon: document.querySelector("#statusIcon"),
  timer: document.querySelector("#closedTimer"),
  progress: document.querySelector("#timerProgress"),
  faceStatus: document.querySelector("#faceStatus"),
  faceView: document.querySelector("#faceView"),
  smsStatus: document.querySelector("#smsStatus"),
  smsDetail: document.querySelector("#smsDetail"),
};

const smsLabels = {
  idle: ["Ready", "Alert sends after 5 seconds"],
  sending: ["Sending", "Requesting Twilio delivery"],
  sent: ["Sent", "Alert request accepted"],
  failed: ["Failed", "Check server configuration"],
  cooldown: ["Cooldown", "Duplicate alert prevented"],
  disabled: ["Disabled", "Configure the server-side .env"],
};

function setStatusTone(tone) {
  elements.icon.className = `status-icon ${tone}`;
}

function render(status) {
  const running = Boolean(status.running);
  elements.start.disabled = running;
  elements.stop.disabled = !running;
  elements.liveBadge.classList.toggle("is-live", running && status.camera_ready);
  elements.liveBadge.classList.toggle("is-off", !running || !status.camera_ready);
  elements.liveText.textContent = running && status.camera_ready ? "Live" : "Offline";
  elements.alarm.classList.toggle("is-active", Boolean(status.alarm_active));

  const seconds = Number(status.closed_seconds || 0);
  elements.timer.textContent = `${seconds.toFixed(1)}s`;
  elements.progress.style.width = `${Math.min((seconds / 3) * 100, 100)}%`;
  elements.message.textContent = status.message || "Waiting for monitor status.";

  if (!running) {
    elements.title.textContent = "Ready to monitor";
    setStatusTone("neutral");
  } else if (status.alarm_active) {
    elements.title.textContent = "Drowsiness detected";
    setStatusTone("danger");
  } else if (status.low_light) {
    elements.title.textContent = "Too dark";
    setStatusTone("warning");
  } else if (!status.face_detected) {
    elements.title.textContent = "Face not detected";
    setStatusTone("warning");
  } else if (status.eyes === "calibrating") {
    elements.title.textContent = "Calibrating";
    setStatusTone("warning");
  } else if (status.eyes === "open") {
    elements.title.textContent = "Driver appears alert";
    setStatusTone("safe");
  } else {
    elements.title.textContent = "Checking eye state";
    setStatusTone("warning");
  }

  const modeLabel = status.detector_mode === "landmarks" ? " · accurate mode"
    : status.detector_mode === "haar" ? " · basic mode" : "";
  if (status.face_detected) {
    elements.faceStatus.textContent = "Detected";
    elements.faceView.textContent = (status.face_view || "Tracked view") + modeLabel;
  } else {
    elements.faceStatus.textContent = running ? "Searching" : "Waiting";
    elements.faceView.textContent = "Frontal + side profiles" + modeLabel;
  }

  const [smsTitle, smsDetail] = smsLabels[status.sms_status] || smsLabels.idle;
  elements.smsStatus.textContent = smsTitle;
  elements.smsDetail.textContent = smsDetail;
}

async function postAction(path) {
  elements.start.disabled = true;
  elements.stop.disabled = true;
  try {
    const response = await fetch(path, {
      method: "POST",
      headers: {
        "Accept": "application/json",
        "X-Dashboard-Token": dashboardToken,
      },
    });
    if (!response.ok) throw new Error(`Request failed: ${response.status}`);
    const data = await response.json();
    render(data.status);
  } catch (error) {
    elements.message.textContent = "The local monitoring server did not respond.";
    console.error(error);
  }
}

async function refreshStatus() {
  try {
    const response = await fetch("/api/status", {
      cache: "no-store",
      headers: { "X-Dashboard-Token": dashboardToken },
    });
    if (!response.ok) throw new Error(`Status failed: ${response.status}`);
    render(await response.json());
  } catch (error) {
    elements.liveBadge.classList.remove("is-live");
    elements.liveText.textContent = "Disconnected";
    elements.message.textContent = "Unable to reach the local monitoring server.";
  }
}

elements.start.addEventListener("click", () => postAction("/api/start"));
elements.stop.addEventListener("click", () => postAction("/api/stop"));

refreshStatus();
setInterval(refreshStatus, 750);
