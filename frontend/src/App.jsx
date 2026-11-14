import React, { useEffect, useRef, useState } from "react";
import "./App.css";

import {
  PieChart,
  Pie,
  Cell,
  Tooltip,
  Legend,
  ResponsiveContainer
} from "recharts";

const API = "http://127.0.0.1:8000";

const COLORS = [
  "#35d69b",
  "#60a5fa",
  "#ffad55",
  "#ed6c76",
  "#64748b"
];

// =====================================================
// STATUS CLASSIFICATION
// =====================================================

function getStatusCategory(face) {
  const status = (
    face?.attention_status || "unknown"
  ).toLowerCase().trim();

  if (
    face?.is_drowsy === true ||
    face?.possible_yawn === true ||
    status.includes("drows")
  ) {
    return "drowsy";
  }

  if (status === "attentive" || status === "focused") {
    return "attentive";
  }

  if (status === "possibly attentive") {
    return "possibly";
  }

  if (
    status === "distracted" ||
    status === "possible looking away"
  ) {
    return "distracted";
  }

  return "unknown";
}

export default function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const timerRef = useRef(null);
  const busyRef = useRef(false);
  const previewUrlRef = useRef("");
  const startTimeoutRef = useRef(null);

  const [cameraOn, setCameraOn] = useState(false);
  const [backend, setBackend] = useState(false);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [history, setHistory] = useState([]);
  const [error, setError] = useState("");
  const [preview, setPreview] = useState("");
  const [file, setFile] = useState(null);
  const [fileType, setFileType] = useState("");

  // Cumulative session statistics.
  // These remain while the page is open.
  const [sessionCounts, setSessionCounts] = useState({
    attentive: 0,
    possibly: 0,
    distracted: 0,
    drowsy: 0,
    unknown: 0,
    scoreSum: 0,
    scoreCount: 0,
    frames: 0
  });

  // =====================================================
  // FACE DATA
  // =====================================================

  const faces = results?.faces || [];

  // =====================================================
  // CURRENT FRAME STUDENT COUNTS
  // =====================================================

  const counts = faces.reduce(
    (acc, face) => {
      const category = getStatusCategory(face);
      acc[category]++;
      return acc;
    },
    {
      attentive: 0,
      possibly: 0,
      distracted: 0,
      drowsy: 0,
      unknown: 0
    }
  );

  const focused = counts.attentive;
  const possiblyAttentive = counts.possibly;
  const distracted = counts.distracted;
  const drowsy = counts.drowsy;
  const unknown = counts.unknown;

  const assessedStudents =
    focused +
    possiblyAttentive +
    distracted +
    drowsy;

  const totalPeople =
    results?.total_people ?? faces.length;

  const visibleFaces =
    results?.visible_faces ?? faces.length;

  // =====================================================
  // CURRENT FRAME ATTENTION SCORE
  // =====================================================

  const attention =
    assessedStudents > 0
      ? (focused / assessedStudents) * 100
      : null;

  // =====================================================
  // CURRENT FRAME ENGAGEMENT
  // =====================================================

  const validScores = faces
    .filter(face => getStatusCategory(face) !== "unknown")
    .map(face => face.attention_score)
    .filter(
      score =>
        typeof score === "number" &&
        Number.isFinite(score)
    );

  const engagement =
    validScores.length > 0
      ? validScores.reduce((sum, score) => sum + score, 0) /
        validScores.length
      : null;

  // =====================================================
  // FIRST FACE
  // =====================================================

  const firstFace = faces[0] || {};
  const pose = firstFace.head_pose || firstFace.pose || firstFace;

  // =====================================================
  // SESSION-WIDE PIE CHART AND CLASS SUMMARY
  // =====================================================

  const sessionTotal =
    sessionCounts.attentive +
    sessionCounts.possibly +
    sessionCounts.distracted +
    sessionCounts.drowsy +
    sessionCounts.unknown;

  const sessionAssessed =
    sessionCounts.attentive +
    sessionCounts.possibly +
    sessionCounts.distracted +
    sessionCounts.drowsy;

  const sessionAttention =
    sessionAssessed > 0
      ? (sessionCounts.attentive / sessionAssessed) * 100
      : null;

  const sessionEngagement =
    sessionCounts.scoreCount > 0
      ? sessionCounts.scoreSum / sessionCounts.scoreCount
      : null;

  const attentionData = [
    { name: "Attentive", value: sessionCounts.attentive },
    { name: "Possibly attentive", value: sessionCounts.possibly },
    { name: "Distracted", value: sessionCounts.distracted },
    { name: "Drowsy", value: sessionCounts.drowsy },
    { name: "Unknown", value: sessionCounts.unknown }
  ].filter(item => item.value > 0);

  const COLORS_BY_NAME = {
    "Attentive": "#35d69b",
    "Possibly attentive": "#60a5fa",
    "Distracted": "#ffad55",
    "Drowsy": "#ed6c76",
    "Unknown": "#64748b"
  };

  // =====================================================
  // LIFECYCLE
  // =====================================================

  useEffect(() => {
    checkBackend();

    return () => {
      clearInterval(timerRef.current);
      clearTimeout(startTimeoutRef.current);

      if (streamRef.current) {
        streamRef.current
          .getTracks()
          .forEach(track => track.stop());
      }

      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current);
      }
    };
  }, []);

  // =====================================================
  // BACKEND HEALTH
  // =====================================================

  async function checkBackend() {
    try {
      const response = await fetch(`${API}/health`);
      setBackend(response.ok);
    } catch {
      setBackend(false);
    }
  }

  // =====================================================
  // UPDATE RESULTS AND SESSION STATISTICS
  // =====================================================

  function updateData(data) {
    setResults(data);

    const detectedFaces = Array.isArray(data.faces)
      ? data.faces
      : [];

    const frameCounts = {
      attentive: 0,
      possibly: 0,
      distracted: 0,
      drowsy: 0,
      unknown: 0
    };

    let frameScoreSum = 0;
    let frameScoreCount = 0;

    detectedFaces.forEach(face => {
      const category = getStatusCategory(face);

      frameCounts[category] += 1;

      const score = Number(face.attention_score);

      if (
        category !== "unknown" &&
        face.attention_score !== null &&
        face.attention_score !== undefined &&
        Number.isFinite(score)
      ) {
        frameScoreSum += score;
        frameScoreCount += 1;
      }
    });

    const assessedInFrame =
      frameCounts.attentive +
      frameCounts.possibly +
      frameCounts.distracted +
      frameCounts.drowsy;

    const frameAttention =
      assessedInFrame > 0
        ? (frameCounts.attentive / assessedInFrame) * 100
        : null;

    if (frameAttention !== null) {
      setHistory(old => [
        ...old.slice(-19),
        frameAttention
      ]);
    }

    // Accumulate each analysed frame's face observations.
    setSessionCounts(old => ({
      attentive: old.attentive + frameCounts.attentive,
      possibly: old.possibly + frameCounts.possibly,
      distracted: old.distracted + frameCounts.distracted,
      drowsy: old.drowsy + frameCounts.drowsy,
      unknown: old.unknown + frameCounts.unknown,
      scoreSum: old.scoreSum + frameScoreSum,
      scoreCount: old.scoreCount + frameScoreCount,
      frames: old.frames + 1
    }));
  }

  // =====================================================
  // STOP CAMERA
  // =====================================================

  function stopCamera() {
    clearInterval(timerRef.current);
    clearTimeout(startTimeoutRef.current);

    timerRef.current = null;
    startTimeoutRef.current = null;

    if (streamRef.current) {
      streamRef.current
        .getTracks()
        .forEach(track => track.stop());

      streamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
    }

    busyRef.current = false;
    setCameraOn(false);
  }

  // =====================================================
  // START LIVE CAMERA
  // =====================================================

  async function startCamera() {
    try {
      setError("");

      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error(
          "Camera requires localhost or HTTPS."
        );
      }

      clearInterval(timerRef.current);
      clearTimeout(startTimeoutRef.current);

      timerRef.current = null;
      startTimeoutRef.current = null;

      if (streamRef.current) {
        streamRef.current
          .getTracks()
          .forEach(track => track.stop());

        streamRef.current = null;
      }

      const video = videoRef.current;

      if (!video) {
        throw new Error("Video element not found.");
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          facingMode: "user"
        },
        audio: false
      });

      streamRef.current = stream;

      video.srcObject = stream;
      video.autoplay = true;
      video.muted = true;
      video.playsInline = true;

      setFile(null);
      setPreview("");
      setFileType("camera");

      // Clear only the current frame display.
      // Do NOT clear cumulative session statistics.
      setResults(null);

      setCameraOn(true);

      if (video.readyState < 1) {
        await new Promise((resolve, reject) => {
          video.onloadedmetadata = resolve;

          video.onerror = () => {
            reject(
              new Error("Could not load camera stream.")
            );
          };
        });
      }

      // Start continuous video playback.
      await video.play();

      // Analyse frames separately from live video.
      startTimeoutRef.current = setTimeout(() => {
        if (!streamRef.current) return;

        captureFrame();

        timerRef.current = setInterval(() => {
          captureFrame();
        }, 1000);

      }, 1000);

    } catch (err) {
      console.error("Camera error:", err);

      setError("Camera error: " + err.message);

      clearInterval(timerRef.current);
      clearTimeout(startTimeoutRef.current);

      timerRef.current = null;
      startTimeoutRef.current = null;

      if (streamRef.current) {
        streamRef.current
          .getTracks()
          .forEach(track => track.stop());

        streamRef.current = null;
      }

      setCameraOn(false);
    }
  }

  // =====================================================
  // CAPTURE LIVE CAMERA FRAME FOR ANALYSIS
  // =====================================================

  async function captureFrame() {
    const video = videoRef.current;
    const canvas = canvasRef.current;

    if (
      busyRef.current ||
      !video ||
      !canvas ||
      video.readyState < 2 ||
      !video.videoWidth ||
      !streamRef.current
    ) {
      return;
    }

    busyRef.current = true;

    try {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;

      const context = canvas.getContext("2d");

      context.drawImage(
        video,
        0,
        0,
        canvas.width,
        canvas.height
      );

      const blob = await new Promise(resolve => {
        canvas.toBlob(
          resolve,
          "image/jpeg",
          0.85
        );
      });

      if (!blob) {
        throw new Error(
          "Could not capture camera frame."
        );
      }

      const formData = new FormData();

      formData.append(
        "file",
        blob,
        "camera.jpg"
      );

      const response = await fetch(
        `${API}/analyze`,
        {
          method: "POST",
          body: formData
        }
      );

      if (!response.ok) {
        throw new Error(
          await response.text()
        );
      }

      const data = await response.json();

      updateData(data);
      setBackend(true);

    } catch (err) {
      console.error("Frame analysis error:", err);

      setError(err.message);
      setBackend(false);

    } finally {
      busyRef.current = false;
    }
  }

  // =====================================================
  // UPLOAD IMAGE OR VIDEO
  // =====================================================

  function handleUpload(event) {
    const selected = event.target.files?.[0];

    if (!selected) return;

    stopCamera();

    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
    }

    setFile(selected);
    setResults(null);
    setHistory([]);
    setError("");

    const type = selected.type.startsWith("video")
      ? "video"
      : "image";

    setFileType(type);

    const url = URL.createObjectURL(selected);

    previewUrlRef.current = url;
    setPreview(url);
  }

  // =====================================================
  // ANALYZE UPLOADED FILE
  // =====================================================

  async function analyzeUpload() {
    if (!file) return;

    setLoading(true);
    setError("");

    try {
      const formData = new FormData();

      formData.append("file", file);

      const endpoint =
        fileType === "video"
          ? "/analyze-video"
          : "/analyze";

      const response = await fetch(
        `${API}${endpoint}`,
        {
          method: "POST",
          body: formData
        }
      );

      if (!response.ok) {
        throw new Error(
          await response.text()
        );
      }

      const data = await response.json();

      updateData(data);
      setBackend(true);

    } catch (err) {
      setError(err.message);

    } finally {
      setLoading(false);
    }
  }

  // =====================================================
  // STATUS COLORS
  // =====================================================

  function getStatusClass(status, face = {}) {
    const category = getStatusCategory({
      ...face,
      attention_status: status
    });

    if (category === "attentive") return "green";
    if (category === "possibly") return "blue";
    if (category === "distracted") return "red";
    if (category === "drowsy") return "orange";

    return "gray";
  }

  // =====================================================
  // FORMAT NUMBERS
  // =====================================================

  function formatValue(value, digits = 2) {
    const number = Number(value);

    return value !== null &&
      value !== undefined &&
      value !== "" &&
      Number.isFinite(number)
      ? number.toFixed(digits)
      : "--";
  }

  // Convert an angle from -90..+90 degrees into a 0..100% marker.
  function angleToPercent(value) {
    if (
      value === null ||
      value === undefined ||
      value === ""
    ) {
      return null;
    }

    const number = Number(value);

    if (!Number.isFinite(number)) return null;

    return Math.max(
      0,
      Math.min(100, ((number + 90) / 180) * 100)
    );
  }

  // =====================================================
  // FACE BOX COORDINATES
  // =====================================================

  const imageWidth = results?.image_width || 1280;
  const imageHeight = results?.image_height || 720;

  function getFaceBox(face) {
    return face.face_box || face.box || {};
  }

  // =====================================================
  // DASHBOARD UI
  // =====================================================

  return (
    <div className="app">

      {/* HEADER */}
      <header className="topbar">

        <div className="brand">

          <div className="brand-icon">◎</div>

          <div>
            <h1>
              ClassVision<span>AI</span>
            </h1>

            <p>REAL-TIME CLASSROOM INTELLIGENCE</p>
          </div>

        </div>

        <div className="top-actions">

          <span className={`connection ${backend ? "connected" : ""}`}>
            <i />
            {backend ? "System Online" : "Backend Offline"}
          </span>

          <span className={`live-pill ${cameraOn ? "active" : ""}`}>
            <i />
            {cameraOn ? "LIVE" : "READY"}
          </span>

        </div>

      </header>

      <main className="workspace">

        {/* LEFT SIDE */}
        <section className="camera-section">

          <div className="section-top">

            <div>
              <span className="eyebrow">MONITORING</span>
              <h2>Live Classroom Feed</h2>
            </div>

            <span className="feed-tag">
              ● LIVE ANALYSIS
            </span>

          </div>

          {/* CAMERA FRAME */}
          <div className="camera-frame">

            {/* CONTINUOUS LIVE CAMERA */}
            <video
              ref={videoRef}
              autoPlay
              muted
              playsInline
              className="live-camera-video"
              style={{
                display:
                  cameraOn && fileType === "camera"
                    ? "block"
                    : "none",
                width: "100%",
                height: "100%",
                objectFit: "contain",
                background: "#050914"
              }}
            />

            {/* IMAGE PREVIEW */}
            {preview && fileType === "image" && (
              <img
                src={preview}
                alt="Classroom"
              />
            )}

            {/* VIDEO PREVIEW */}
            {preview && fileType === "video" && (
              <video
                src={preview}
                controls
                playsInline
              />
            )}

            {/* EMPTY CAMERA STATE */}
            {!cameraOn && !preview && (
              <div className="camera-placeholder">

                <div className="camera-symbol">◎</div>

                <h3>Classroom feed is waiting</h3>

                <p>
                  Start the camera or upload classroom media
                </p>

              </div>
            )}

            {/* FACE DETECTION BOXES */}
            {(cameraOn || preview) && results && (
              <div className="face-overlay">

                {faces.map((face, index) => {
                  const box = getFaceBox(face);

                  const x = Number(box.x);
                  const y = Number(box.y);
                  const w = Number(box.width);
                  const h = Number(box.height);

                  if (
                    !Number.isFinite(x) ||
                    !Number.isFinite(y) ||
                    !Number.isFinite(w) ||
                    !Number.isFinite(h) ||
                    w <= 0 ||
                    h <= 0
                  ) {
                    return null;
                  }

                  const emotion =
                    face.emotion || "Unknown";

                  const status =
                    face.attention_status || "Unknown";

                  return (
                    <div
                      key={
                        face.person_id ??
                        face.face_id ??
                        index
                      }
                      className={`face-box ${getStatusClass(status, face)}`}
                      style={{
                        left: `${x / imageWidth * 100}%`,
                        top: `${y / imageHeight * 100}%`,
                        width: `${w / imageWidth * 100}%`,
                        height: `${h / imageHeight * 100}%`
                      }}
                    >
                      <span className="face-label">
                        {emotion.toUpperCase()} · {status.toUpperCase()}
                      </span>
                    </div>
                  );
                })}

              </div>
            )}

            <div className="feed-overlay-top">
              <span>CLASSROOM 01</span>
              <span>{visibleFaces} VISIBLE FACES</span>
            </div>

            <div className="feed-overlay-bottom">
              <span>AI FACE DETECTION</span>
              <span>{faces.length} ANALYZED FACES</span>
            </div>

          </div>

          <canvas
            ref={canvasRef}
            hidden
          />

          {/* CAMERA CONTROLS */}
          <div className="camera-controls">

            {!cameraOn ? (
              <button
                className="primary-btn"
                onClick={startCamera}
              >
                ▶ Start Camera
              </button>
            ) : (
              <button
                className="stop-btn"
                onClick={stopCamera}
              >
                ■ Stop Camera
              </button>
            )}

            <label className="secondary-btn">
              ↑ Upload Media

              <input
                type="file"
                accept="image/*,video/*"
                onChange={handleUpload}
                hidden
              />
            </label>

            <button
              className="secondary-btn"
              onClick={analyzeUpload}
              disabled={!file || loading}
            >
              {loading ? "Analyzing..." : "Analyze"}
            </button>

          </div>

          {error && (
            <div className="error-box">
              {error}
            </div>
          )}

          {/* ATTENTION TREND */}
          <div className="trend-panel">

            <div className="panel-heading">

              <div>
                <span className="eyebrow">PERFORMANCE</span>
                <h3>Attention Trend</h3>
              </div>

              <span className="small-tag">
                LATEST SAMPLES
              </span>

            </div>

            <div className="trend-graph">

              {history.length ? (
                history.map((value, index) => (
                  <div
                    className="trend-column"
                    key={index}
                  >
                    <div
                      className="trend-bar"
                      style={{
                        height: `${Math.max(
                          3,
                          Math.min(100, value)
                        )}%`
                      }}
                      title={`${value.toFixed(1)}%`}
                    />
                  </div>
                ))
              ) : (
                <p className="no-data">
                  Waiting for analysis data...
                </p>
              )}

            </div>

            <div className="graph-labels">
              <span>Earlier</span>
              <span>Latest</span>
            </div>

          </div>

        </section>

        {/* RIGHT ANALYTICS */}
        <aside className="analytics">

          {/* ATTENTION SCORE */}
          <section className="focus-panel">

            <div className="focus-heading">

              <div className="focus-icon">◎</div>

              <div>
                <span className="eyebrow">
                  CLASS ATTENTION
                </span>

                <h3>Attention Score</h3>
              </div>

            </div>

            <div className="focus-number">
              {attention == null
                ? "--"
                : attention.toFixed(1)}
              <small>%</small>
            </div>

            <div className="progress-track">
              <div
                style={{
                  width: `${Math.max(
                    0,
                    Math.min(100, attention || 0)
                  )}%`
                }}
              />
            </div>

            <div className="focus-footer">
              <span>Fully attentive students</span>
              <strong>
                {focused} / {assessedStudents}
              </strong>
            </div>

            <div className="focus-footer">
              <span>Possibly attentive</span>
              <strong>{possiblyAttentive}</strong>
            </div>

          </section>

          {/* METRICS */}
          <section className="metric-grid">

            <div className="metric-card">

              <span className="metric-icon">◉</span>

              <strong>
                {formatValue(
                  firstFace.eye_aspect_ratio ?? firstFace.ear,
                  3
                )}
              </strong>

              <small>EAR</small>

              <span className="metric-caption">
                Eye openness
              </span>

            </div>

            <div className="metric-card">

              <span className="metric-icon">◌</span>

              <strong>{totalPeople}</strong>

              <small>PEOPLE</small>

              <span className="metric-caption">
                YOLO detected
              </span>

            </div>

            <div className="metric-card">

              <span className="metric-icon">◎</span>

              <strong>
                {sessionEngagement == null
                  ? "--"
                  : `${sessionEngagement.toFixed(1)}%`}
              </strong>

              <small>ENGAGEMENT</small>

              <span className="metric-caption">
                Average visual score
              </span>

            </div>

          </section>

          {/* HEAD POSITION */}
          <section className="info-panel">

            <div className="panel-heading">
              <h3>Eye & Head Position</h3>
              <span className="small-tag">FACE 01</span>
            </div>

            <div className="position-row">
              <span>Gaze direction</span>
              <strong>
                {firstFace.gaze_direction || "--"}
              </strong>
            </div>

            <div className="position-row">
              <span>Head direction</span>
              <strong>
                {firstFace.head_direction || "--"}
              </strong>
            </div>

            <div className="position-row">
              <span>Eye status</span>
              <strong>
                {firstFace.eye_status || "--"}
              </strong>
            </div>

            <div className="position-row">
              <span>Possible yawn</span>
              <strong>
                {firstFace.possible_yawn
                  ? "Detected"
                  : "Not detected"}
              </strong>
            </div>

            {[
              ["YAW", pose.yaw ?? firstFace.yaw],
              ["PITCH", pose.pitch ?? firstFace.pitch],
              ["ROLL", pose.roll ?? firstFace.roll]
            ].map(([label, value]) => {
              const markerPosition = angleToPercent(value);

              return (
                <div
                  className="pose-row"
                  key={label}
                >

                  <span>{label}</span>

                  <div
                    className="pose-track"
                    style={{ position: "relative" }}
                  >

                    <div
                      style={{
                        position: "absolute",
                        left: "50%",
                        top: "-3px",
                        height: "12px",
                        width: "2px",
                        background: "#71869c",
                        transform: "translateX(-50%)",
                        zIndex: 1
                      }}
                    />

                    {markerPosition !== null && (
                      <div
                        style={{
                          position: "absolute",
                          left: `${markerPosition}%`,
                          top: "50%",
                          width: "11px",
                          height: "11px",
                          borderRadius: "50%",
                          background: "#27e0b2",
                          border: "2px solid #ffffff",
                          boxSizing: "border-box",
                          transform: "translate(-50%, -50%)",
                          transition: "left 0.2s ease",
                          boxShadow: "0 0 8px rgba(39, 224, 178, 0.7)",
                          zIndex: 2
                        }}
                      />
                    )}

                  </div>

                  <strong>
                    {formatValue(value, 1)}°
                  </strong>

                </div>
              );
            })}

          </section>

          {/* SESSION SUMMARY */}
          <section className="info-panel session-panel">

            <div className="panel-heading">
              <h3>Session Summary</h3>
              <span className="small-tag">LIVE SESSION</span>
            </div>

            <div className="pie-chart-container">

              <h4>Class Attention Distribution</h4>

              <p className="metric-caption">
                Cumulative results from analysed frames
              </p>

              {sessionTotal > 0 ? (
                <ResponsiveContainer
                  width="100%"
                  height={300}
                >
                  <PieChart>

                    <Pie
                      data={attentionData}
                      dataKey="value"
                      nameKey="name"
                      cx="50%"
                      cy="50%"
                      outerRadius={100}
                      label={({ name, percent }) =>
                        `${name} ${(percent * 100).toFixed(1)}%`
                      }
                      labelLine
                    >

                      {attentionData.map(entry => (
                        <Cell
                          key={entry.name}
                          fill={COLORS_BY_NAME[entry.name]}
                        />
                      ))}

                    </Pie>

                    <Tooltip />
                    <Legend />

                  </PieChart>
                </ResponsiveContainer>
              ) : (
                <p className="no-data">
                  Waiting for live classroom analysis...
                </p>
              )}

              <div className="session-stats">

                <p>
                  <span>🟢 Attentive</span>
                  <strong>{sessionCounts.attentive}</strong>
                </p>

                <p>
                  <span>🔵 Possibly attentive</span>
                  <strong>{sessionCounts.possibly}</strong>
                </p>

                <p>
                  <span>🟠 Distracted</span>
                  <strong>{sessionCounts.distracted}</strong>
                </p>

                <p>
                  <span>🔴 Drowsy</span>
                  <strong>{sessionCounts.drowsy}</strong>
                </p>

                <p>
                  <span>⚪ Unknown</span>
                  <strong>{sessionCounts.unknown}</strong>
                </p>

              </div>

              <div className="session-stats">

                <p>
                  <span>📊 Total face observations</span>
                  <strong>{sessionTotal}</strong>
                </p>

                <p>
                  <span>🎥 Analysed frames</span>
                  <strong>{sessionCounts.frames}</strong>
                </p>

              </div>

              <div className="session-score">

                <strong>
                  {sessionAttention == null
                    ? "--"
                    : `${sessionAttention.toFixed(1)}%`}
                </strong>

                <span>OVERALL SESSION ATTENTION</span>

              </div>

            </div>

          </section>

        </aside>

        {/* STUDENT TABLE */}
        <section className="student-panel">

          <div className="panel-heading">

            <div>
              <span className="eyebrow">
                INDIVIDUAL ANALYSIS
              </span>

              <h3>Student Attention Details</h3>
            </div>

            <span className="small-tag">
              {faces.length} FACES
            </span>

          </div>

          <div className="table-scroll">

            <table>

              <thead>
                <tr>
                  <th>STUDENT</th>
                  <th>EMOTION</th>
                  <th>ATTENTION</th>
                  <th>HEAD DIRECTION</th>
                  <th>EYE STATUS</th>
                  <th>BLINKS</th>
                  <th>YAWN</th>
                  <th>CONFIDENCE</th>
                </tr>
              </thead>

              <tbody>

                {faces.length ? (
                  faces.map((face, index) => {
                    const category = getStatusCategory(face);

                    const displayStatus =
                      category === "drowsy"
                        ? "Drowsy"
                        : face.attention_status || "Unknown";

                    return (
                      <tr
                        key={
                          face.person_id ??
                          face.face_id ??
                          index
                        }
                      >

                        <td>
                          Person {face.person_id ?? index + 1}
                        </td>

                        <td>
                          {face.emotion || "--"}
                        </td>

                        <td>
                          <span
                            className={`status-badge ${getStatusClass(
                              displayStatus,
                              face
                            )}`}
                          >
                            {displayStatus}
                          </span>
                        </td>

                        <td>
                          {face.head_direction || "--"}
                        </td>

                        <td>
                          {face.eye_status || "--"}
                        </td>

                        <td>
                          {face.blink_count ?? 0}
                        </td>

                        <td>
                          {face.possible_yawn
                            ? "Possible yawn"
                            : "No"}
                        </td>

                        <td>
                          {face.emotion_confidence == null
                            ? "--"
                            : `${formatValue(
                                face.emotion_confidence,
                                1
                              )}%`}
                        </td>

                      </tr>
                    );
                  })
                ) : (
                  <tr>
                    <td
                      colSpan="8"
                      className="no-data"
                    >
                      No student data yet. Start camera analysis.
                    </td>
                  </tr>
                )}

              </tbody>

            </table>

          </div>

        </section>

      </main>

      <footer className="footer">
        <span>ClassVision AI</span>
        <span>AI-powered classroom monitoring</span>
      </footer>

    </div>
  );
}