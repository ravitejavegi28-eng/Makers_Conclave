const video = document.getElementById("beachVideo");
const videoStage = document.getElementById("videoStage");
const boxLayer = document.getElementById("boxLayer");
const playToggle = document.getElementById("playToggle");
const playIcon = document.getElementById("playIcon");
const pauseIcon = document.getElementById("pauseIcon");
const restartButton = document.getElementById("restartButton");
const muteButton = document.getElementById("muteButton");
const volumeIcon = document.getElementById("volumeIcon");
const mutedIcon = document.getElementById("mutedIcon");
const progressFill = document.getElementById("progressFill");
const feedClock = document.getElementById("feedClock");
const durationLabel = document.getElementById("durationLabel");
const systemStatus = document.getElementById("systemStatus");
const systemDot = document.getElementById("systemDot");
const decisionBanner = document.getElementById("decisionBanner");
const riskDial = document.getElementById("riskDial");
const riskLevel = document.getElementById("riskLevel");
const riskScore = document.getElementById("riskScore");
const riskFill = document.getElementById("riskFill");
const totalCount = document.getElementById("totalCount");
const swimCount = document.getElementById("swimCount");
const drownCount = document.getElementById("drownCount");
const outCount = document.getElementById("outCount");
const subjectId = document.getElementById("subjectId");
const durationValue = document.getElementById("durationValue");
const durationFill = document.getElementById("durationFill");
const confidenceValue = document.getElementById("confidenceValue");
const confidenceFill = document.getElementById("confidenceFill");
const rescueCard = document.getElementById("rescueCard");
const alertState = document.getElementById("alertState");
const activeEvent = document.getElementById("activeEvent");
const timeline = document.getElementById("timeline");

const events = [
  {
    time: 0,
    title: "Water scan",
    detail: "Low visibility frame analysis starts.",
  },
  {
    time: 2.2,
    title: "Crowd frame",
    detail: "Multiple swimmers are classified.",
  },
  {
    time: 4.8,
    title: "Stable motion",
    detail: "Subject is still marked swimming.",
  },
  {
    time: 6.5,
    title: "Risk rising",
    detail: "A drowning candidate is tracked.",
  },
  {
    time: 8.3,
    title: "Alert zone",
    detail: "Duration passes the rescue threshold.",
    alert: true,
  },
];

const scenes = [
  {
    start: 0,
    end: 2.2,
    total: 1,
    swimming: 1,
    drowning: 0,
    out: 0,
    confidence: 0.18,
    riskStart: 14,
    riskEnd: 25,
    banner: "Scanning underwater movement",
    status: "Low visibility",
    subject: "No tracked subject",
    boxes: [
      { label: "Swimming 0.18", x: 30, y: 22, w: 28, h: 52, type: "normal" },
    ],
  },
  {
    start: 2.2,
    end: 4.8,
    total: 36,
    swimming: 35,
    drowning: 1,
    out: 0,
    confidence: 0.16,
    riskStart: 31,
    riskEnd: 48,
    banner: "Crowd scan: one weak drowning candidate",
    status: "Watch",
    subject: "Candidate A",
    boxes: [
      { label: "Swimming 0.40", x: 31, y: 36, w: 12, h: 18, type: "normal" },
      { label: "Swimming 0.33", x: 6, y: 27, w: 13, h: 18, type: "normal" },
      { label: "Swimming 0.58", x: 56, y: 61, w: 13, h: 17, type: "normal" },
      { label: "Swimming 0.38", x: 82, y: 43, w: 11, h: 18, type: "normal" },
      { label: "Drowning 0.14", x: 83, y: 21, w: 12, h: 18, type: "warning" },
    ],
  },
  {
    start: 4.8,
    end: 6.5,
    total: 1,
    swimming: 1,
    drowning: 0,
    out: 0,
    confidence: 0.5,
    riskStart: 18,
    riskEnd: 28,
    banner: "Single subject classified as swimming",
    status: "Standby",
    subject: "No tracked subject",
    boxes: [
      { label: "Swimming 0.50", x: 36, y: 15, w: 16, h: 60, type: "normal" },
    ],
  },
  {
    start: 6.5,
    end: 8.3,
    total: 24,
    swimming: 23,
    drowning: 1,
    out: 0,
    confidence: 0.22,
    riskStart: 61,
    riskEnd: 82,
    banner: "High risk: drowning candidate tracked",
    status: "High Risk",
    subject: "Person 1",
    drowningStart: 6.1,
    boxes: [
      { label: "Drowning 0.12", x: 20, y: 20, w: 14, h: 25, type: "danger" },
      { label: "Swimming 0.66", x: 74, y: 34, w: 13, h: 19, type: "normal" },
      { label: "Swimming 0.52", x: 73, y: 62, w: 13, h: 18, type: "normal" },
    ],
  },
  {
    start: 8.3,
    end: 10.2,
    total: 1,
    swimming: 0,
    drowning: 1,
    out: 0,
    confidence: 0.3,
    riskStart: 84,
    riskEnd: 100,
    banner: "Critical alert: rescue response required",
    status: "Critical",
    subject: "Person 1",
    drowningStart: 6.1,
    boxes: [
      { label: "Drowning 0.30", x: 3, y: 18, w: 50, h: 70, type: "danger" },
    ],
  },
];

function formatClock(seconds) {
  const safeSeconds = Math.max(0, seconds || 0);
  const mins = Math.floor(safeSeconds / 60);
  const secs = Math.floor(safeSeconds % 60);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}

function lerp(start, end, amount) {
  return start + (end - start) * amount;
}

function getScene(time) {
  return scenes.find((scene) => time >= scene.start && time < scene.end) || scenes[0];
}

function getRiskLevel(score) {
  if (score >= 81) return "CRITICAL";
  if (score >= 61) return "HIGH";
  if (score >= 31) return "MEDIUM";
  return "LOW";
}

function getRiskColor(level) {
  if (level === "CRITICAL") return "var(--red)";
  if (level === "HIGH") return "var(--orange)";
  if (level === "MEDIUM") return "var(--amber)";
  return "var(--green)";
}

function requestPlayback() {
  const playRequest = video.play();
  if (playRequest && typeof playRequest.catch === "function") {
    playRequest.catch(() => {
      systemStatus.textContent = "Press play to start";
      setPlayState(false);
    });
  }
}

function setPlayState(isPlaying) {
  playIcon.hidden = isPlaying;
  pauseIcon.hidden = !isPlaying;
}

function setMuteState(isMuted) {
  volumeIcon.hidden = isMuted;
  mutedIcon.hidden = !isMuted;
}

function renderBoxes(scene) {
  boxLayer.innerHTML = scene.boxes
    .map(
      (box) => `
        <div class="detect-box ${box.type}" style="left:${box.x}%; top:${box.y}%; width:${box.w}%; height:${box.h}%;">
          <span>${box.label}</span>
        </div>
      `,
    )
    .join("");
}

function renderTimeline(currentTime) {
  timeline.innerHTML = events
    .map((event, index) => {
      const nextEvent = events[index + 1];
      const isActive = currentTime >= event.time && (!nextEvent || currentTime < nextEvent.time);
      const classes = [isActive ? "active" : "", event.alert ? "alert" : ""]
        .filter(Boolean)
        .join(" ");

      if (isActive) {
        activeEvent.textContent = event.title;
      }

      return `
        <li class="${classes}">
          <time>${formatClock(event.time)}</time>
          <strong>${event.title}</strong>
          <span>${event.detail}</span>
        </li>
      `;
    })
    .join("");
}

function updateDashboard() {
  const currentTime = video.currentTime || 0;
  const duration = video.duration || 10;
  const scene = getScene(currentTime);
  const segmentProgress = clamp((currentTime - scene.start) / (scene.end - scene.start), 0, 1);
  const score = Math.round(lerp(scene.riskStart, scene.riskEnd, segmentProgress));
  const level = getRiskLevel(score);
  const riskColor = getRiskColor(level);
  const drowningDuration = scene.drowningStart ? Math.max(0, currentTime - scene.drowningStart) : 0;

  feedClock.textContent = formatClock(currentTime);
  durationLabel.textContent = formatClock(duration);
  progressFill.style.width = `${clamp((currentTime / duration) * 100, 0, 100)}%`;

  riskLevel.textContent = level;
  riskScore.textContent = score;
  riskFill.style.width = `${score}%`;
  riskDial.style.setProperty("--risk", `${score * 3.6}deg`);
  riskDial.style.setProperty("--risk-color", riskColor);

  totalCount.textContent = scene.total;
  swimCount.textContent = scene.swimming;
  drownCount.textContent = scene.drowning;
  outCount.textContent = scene.out;

  confidenceValue.textContent = `${Math.round(scene.confidence * 100)}%`;
  confidenceFill.style.width = `${scene.confidence * 100}%`;
  durationValue.textContent = `${drowningDuration.toFixed(1)}s`;
  durationFill.style.width = `${clamp((drowningDuration / 3) * 100, 0, 100)}%`;

  subjectId.textContent = scene.subject;
  alertState.textContent = scene.status;
  decisionBanner.textContent = scene.banner;

  decisionBanner.className = "decision-banner";
  rescueCard.className = "rescue-card";
  videoStage.classList.remove("critical");

  if (level === "HIGH") {
    decisionBanner.classList.add("high");
  }

  if (level === "CRITICAL") {
    decisionBanner.classList.add("critical");
    rescueCard.classList.add("critical");
    videoStage.classList.add("critical");
  }

  systemStatus.textContent = video.paused ? "Simulator paused" : "Analyzing simulator";
  systemDot.style.background = riskColor;

  renderBoxes(scene);
  renderTimeline(currentTime);
}

playToggle.addEventListener("click", () => {
  if (video.paused) {
    requestPlayback();
  } else {
    video.pause();
  }
});

restartButton.addEventListener("click", () => {
  video.currentTime = 0;
  requestPlayback();
});

muteButton.addEventListener("click", () => {
  video.muted = !video.muted;
  setMuteState(video.muted);
});

video.addEventListener("play", () => {
  setPlayState(true);
  updateDashboard();
});

video.addEventListener("pause", () => {
  setPlayState(false);
  updateDashboard();
});

video.addEventListener("timeupdate", updateDashboard);
video.addEventListener("loadedmetadata", updateDashboard);
video.addEventListener("ended", () => {
  setPlayState(false);
  systemStatus.textContent = "Simulator complete";
});

setPlayState(false);
setMuteState(video.muted);
renderTimeline(0);
updateDashboard();
