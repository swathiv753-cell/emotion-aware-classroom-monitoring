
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

//const API = "http://127.0.0.1:8000";
const API = "https://classvisionai2026.duckdns.org";


// =====================================================
// STATUS CLASSIFICATION
// =====================================================

function getStatusCategory(face) {
  const eyeStatus = String(face?.eye_status || "").toLowerCase().trim();
  const headDirection = String(face?.head_direction || "").toLowerCase().trim();

  const eyesClosed =
    ["closed", "eyes closed", "fully closed", "both eyes closed"].includes(eyeStatus);

  if (face?.is_drowsy === true || eyesClosed) {
    return "drowsy";
  }

  const headAway =
    headDirection.includes("left") ||
    headDirection.includes("right") ||
    headDirection.includes("down") ||
    headDirection.includes("away") ||
    headDirection.includes("turned");

  if (headAway) return "distracted";

  const eyesOpen =
    ["open", "eyes open", "fully open"].includes(eyeStatus);

  const headForward =
    headDirection.includes("forward") ||
    headDirection.includes("front") ||
    headDirection.includes("center") ||
    headDirection.includes("centre");

  if (eyesOpen && headForward) return "attentive";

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

  // ALERT TRACKING
  const alertTrackingRef = useRef({});
  const audioContextRef = useRef(null);
  const alertSoundIntervalRef = useRef(null);

  const [activeAlerts, setActiveAlerts] = useState([]);
  const [alertHistory, setAlertHistory] = useState([]);
  const [soundEnabled, setSoundEnabled] = useState(true);

  const [cameraOn, setCameraOn] = useState(false);
  const [backend, setBackend] = useState(false);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [history, setHistory] = useState([]);
  const [error, setError] = useState("");
  const [preview, setPreview] = useState("");
  const [file, setFile] = useState(null);
  const [attention_percentage, setAttentionPercentage] = useState(null);
  const [fileType, setFileType] = useState("");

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

  const faces = Array.isArray(results?.faces) ? results.faces : [];

  // =====================================================
  // UDL TEACHING RECOMMENDATIONS
  // =====================================================

  const udlRecommendations = (() => {
    const recommendations = [];

    const hasDrowsy = faces.some(
      face => getStatusCategory(face) === "drowsy"
    );

    const hasDistracted = faces.some(
      face => getStatusCategory(face) === "distracted"
    );

    const assessedFaces = faces.filter(
      face => getStatusCategory(face) !== "unknown"
    );

    const attentiveFaces = faces.filter(
      face => getStatusCategory(face) === "attentive"
    );

    const classAttention =
      assessedFaces.length > 0
        ? (attentiveFaces.length / assessedFaces.length) * 100
        : null;

    const detectedEmotions = faces.map(
      face => String(face.emotion || "").toLowerCase().trim()
    );

    // REPRESENTATION
    if (
      detectedEmotions.some(
        emotion => ["sad", "angry", "fear", "fearful"].includes(emotion)
      )
    ) {
      recommendations.push({
        principle: "Multiple Means of Representation",
        title: "Use Visual Learning Materials",
        message:
          "Consider explaining the topic using different formats.",
        suggestions: [
          "Use diagrams and flowcharts.",
          "Explain concepts using real-world examples.",
          "Provide a short written summary."
        ]
      });
    }

    // ENGAGEMENT
    if (
      hasDrowsy ||
      (classAttention !== null && classAttention < 60)
    ) {
      recommendations.push({
        principle: "Multiple Means of Engagement",
        title: "Increase Classroom Engagement",
        message:
          "Consider changing the learning activity to encourage participation.",
        suggestions: [
          "Conduct a short interactive quiz.",
          "Start a question-and-answer session.",
          "Include a short stretch break."
        ]
      });
    }

    // ACTION AND EXPRESSION
    if (hasDistracted) {
      recommendations.push({
        principle: "Multiple Means of Action and Expression",
        title: "Provide Different Participation Methods",
        message:
          "Give students different ways to participate and demonstrate understanding.",
        suggestions: [
          "Allow students to write their answers.",
          "Encourage verbal participation.",
          "Include group activities."
        ]
      });
    }

    return recommendations;
  })();

  const counts = faces.reduce(
    (acc, face) => {
      acc[getStatusCategory(face)]++;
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
    focused + possiblyAttentive + distracted + drowsy;

  const totalPeople = results?.total_people ?? faces.length;
  const visibleFaces = results?.visible_faces ?? faces.length;

  const attention =
    assessedStudents > 0
      ? ((focused + possiblyAttentive) / assessedStudents) * 100
      : null;

  // =====================================================
  // CURRENT ENGAGEMENT
  // =====================================================

  const validScores = faces
    .filter(face => getStatusCategory(face) !== "unknown")
    .map(face => face.attention_score)
    .filter(
      score =>
        score !== null &&
        score !== undefined &&
        score !== "" &&
        Number.isFinite(Number(score))
    )
    .map(Number);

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
  // SESSION STATISTICS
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
      ? ((sessionCounts.attentive + sessionCounts.possibly) /
          sessionAssessed) * 100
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
    Attentive: "#35d69b",
    "Possibly attentive": "#60a5fa",
    Distracted: "#ffad55",
    Drowsy: "#ed6c76",
    Unknown: "#64748b"
  };

  // =====================================================
  // ALERT COUNTS
  // =====================================================

  const drowsinessAlertCount = activeAlerts.filter(
    alert => alert.category === "drowsy"
  ).length;

  const distractionAlertCount = activeAlerts.filter(
    alert => alert.category === "distracted"
  ).length;

  // =====================================================
  // AUDIO SYSTEM
  // =====================================================

  function unlockAudio() {
    try {
      const AudioContextClass =
        window.AudioContext || window.webkitAudioContext;

      if (!AudioContextClass) return;

      if (!audioContextRef.current) {
        audioContextRef.current = new AudioContextClass();
      }

      if (audioContextRef.current.state === "suspended") {
        audioContextRef.current.resume();
      }
    } catch (err) {
      console.error("Audio initialization failed:", err);
    }
  }

  function playAlertSound(category) {
    if (!soundEnabled) return;

    try {
      unlockAudio();

      const audioContext = audioContextRef.current;
      if (!audioContext) return;

      const oscillator = audioContext.createOscillator();
      const gain = audioContext.createGain();

      oscillator.connect(gain);
      gain.connect(audioContext.destination);

      oscillator.type = "sine";

      oscillator.frequency.value =
        category === "drowsy" ? 880 : 620;

      gain.gain.setValueAtTime(0.0001, audioContext.currentTime);
      gain.gain.exponentialRampToValueAtTime(
        0.25,
        audioContext.currentTime + 0.05
      );

      gain.gain.exponentialRampToValueAtTime(
        0.0001,
        audioContext.currentTime + 0.7
      );

      oscillator.start(audioContext.currentTime);
      oscillator.stop(audioContext.currentTime + 0.75);

    } catch (err) {
      console.error("Alert sound error:", err);
    }
  }

  function toggleSound() {
    const newValue = !soundEnabled;
    setSoundEnabled(newValue);

    if (newValue) {
      unlockAudio();
      playAlertSound("distracted");
    }
  }

  // =====================================================
  // CONTINUOUS ALARM LOOP (UNTIL ATTENTIVE)
  // =====================================================

  useEffect(() => {
    clearInterval(alertSoundIntervalRef.current);
    alertSoundIntervalRef.current = null;

    if (!soundEnabled || activeAlerts.length === 0) return;

    const hasDrowsy = activeAlerts.some(a => a.category === "drowsy");
    const category = hasDrowsy ? "drowsy" : "distracted";
    const intervalMs = hasDrowsy ? 1000 : 1500;

    playAlertSound(category);

    alertSoundIntervalRef.current = setInterval(() => {
      playAlertSound(category);
    }, intervalMs);

    return () => {
      clearInterval(alertSoundIntervalRef.current);
      alertSoundIntervalRef.current = null;
    };
  }, [activeAlerts, soundEnabled]);

  // =====================================================
  // LIFECYCLE
  // =====================================================

  useEffect(() => {
    checkBackend();

    return () => {
      clearInterval(timerRef.current);
      clearTimeout(startTimeoutRef.current);
      clearInterval(alertSoundIntervalRef.current);

      if (streamRef.current) {
        streamRef.current.getTracks().forEach(track => track.stop());
      }

      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current);
      }

      if (audioContextRef.current) {
        audioContextRef.current.close().catch(() => {});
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
    } catch (err) {
      console.error("Backend health check failed:", err);
      setBackend(false);
    }
  }

  // =====================================================
  // CLASSROOM ALERT SYSTEM
  // =====================================================

  function updateLiveAlerts(detectedFaces) {
    const now = Date.now();
    const trackers = alertTrackingRef.current;
    const nextAlerts = [];

    detectedFaces.forEach((face, index) => {
      const studentId = String(
        face.track_id ??
        face.person_id ??
        face.face_id ??
        `student_${index + 1}`
      );

      const category = getStatusCategory(face);

      let tracker = trackers[studentId];

      if (!tracker) {
        tracker = {
          badSince: null,
          lastBadAt: 0,
          lastSeen: now,
          badCategory: null,
          alerted: false,
          alert: null
        };
      }

      tracker.lastSeen = now;

      const isBad =
        category === "drowsy" ||
        category === "distracted";

      // TRACK CONTINUOUS BAD BEHAVIOUR

      if (isBad) {
        if (tracker.badSince === null) {
          tracker.badSince = now;
          tracker.badCategory = category;
          tracker.alerted = false;
          tracker.alert = null;
        }

        if (tracker.badCategory !== category) {
          tracker.badSince = now;
          tracker.badCategory = category;
          tracker.alerted = false;
          tracker.alert = null;
        }

        tracker.lastBadAt = now;

      } else if (category === "attentive") {
        tracker.badSince = null;
        tracker.badCategory = null;
        tracker.alerted = false;
        tracker.alert = null;

      } else {
        if (now - tracker.lastBadAt > 1500) {
          tracker.badSince = null;
          tracker.badCategory = null;
          tracker.alerted = false;
          tracker.alert = null;
        }
      }

      const duration =
        tracker.badSince !== null
          ? (now - tracker.badSince) / 1000
          : 0;

      let shouldAlert = false;
      let severity = "";
      let title = "";
      let message = "";

      // DROWSINESS ALERT

      if (
        tracker.badCategory === "drowsy" &&
        duration >= 2
      ) {
        shouldAlert = true;
        severity = "urgent";
        title = "Drowsiness Alert";

        message =
          "Student's eyes have remained closed for a sustained period. Possible drowsiness detected.";
      }

      // DISTRACTION ALERT

      else if (
        tracker.badCategory === "distracted" &&
        duration >= 3
      ) {
        shouldAlert = true;
        severity = "warning";
        title = "Distraction Alert";

        message =
          "Student has continuously been looking away from the classroom.";
      }

      // CREATE ALERT ONCE

      if (shouldAlert && !tracker.alerted) {
        tracker.alerted = true;

        const newAlert = {
          id: `${studentId}_${category}_${now}`,
          student: `Student ${index + 1}`,
          studentId,
          category,
          severity,
          title,
          message,
          time: new Date(now).toLocaleTimeString()
        };

        tracker.alert = newAlert;

        setAlertHistory(old => [
          newAlert,
          ...old
        ].slice(0, 30));

        console.log("classroom alert generated:", newAlert);

        playAlertSound(category);

        console.log("CLASSROOM ALERT GENERATED:", newAlert);
      }

      // ADD ACTIVE ALERT

      if (tracker.alerted && tracker.alert) {
        nextAlerts.push({
          ...tracker.alert,
          duration: Math.floor(duration)
        });
      }

      trackers[studentId] = tracker;
    });

    // HANDLE TEMPORARILY MISSING FACES

    Object.keys(trackers).forEach(studentId => {
      const tracker = trackers[studentId];

      if (now - tracker.lastSeen > 5000) {
        delete trackers[studentId];
        return;
      }

      if (
        tracker.alerted &&
        tracker.alert &&
        now - tracker.lastSeen <= 3000
      ) {
        const alreadyAdded = nextAlerts.some(
          alert => alert.studentId === studentId
        );

        if (!alreadyAdded) {
          nextAlerts.push(tracker.alert);
        }
      }
    });

    setActiveAlerts(nextAlerts);
  }

  // =====================================================
  // CLEAR ALERT HISTORY
  // =====================================================

  function clearAlertHistory() {
    setAlertHistory([]);
  }

  // =====================================================
  // UPDATE RESULTS
  // =====================================================

  function updateData(data, isLiveFrame = false) {
    setResults(data);

    console.log("UDL RECOMMENDATIONS:", data?.udl_recommendations);

    const detectedFaces = Array.isArray(data?.faces)
      ? data.faces
      : [];

    if (isLiveFrame) {
      console.log("LIVE ALERT FUNCTION CALLED");

      console.table(
        detectedFaces.map(face => ({
          person: face.person_id,
          track_id: face.track_id,
          eye_status: face.eye_status,
          is_drowsy: face.is_drowsy,
          head_direction: face.head_direction,
          category: getStatusCategory(face)
        }))
      );

      updateLiveAlerts(detectedFaces);
    }

    const backendScore = Number(data?.attention_percentage);

    const hasBackendScore =
      data?.attention_percentage !== null &&
      data?.attention_percentage !== undefined &&
      data?.attention_percentage !== "" &&
      Number.isFinite(backendScore);

    const scores = detectedFaces
      .map(face => face.attention_score)
      .filter(
        score =>
          score !== null &&
          score !== undefined &&
          score !== "" &&
          Number.isFinite(Number(score))
      )
      .map(Number);

    if (hasBackendScore) {
      setAttentionPercentage(backendScore);
    } else if (scores.length > 0) {
      setAttentionPercentage(
        scores.reduce((sum, score) => sum + score, 0) /
          scores.length
      );
    } else {
      setAttentionPercentage(null);
    }

    console.log("FULL API DATA:", data);
    console.log("BACKEND ATTENTION SCORE:", data?.attention_percentage);
    console.log("FACE ATTENTION SCORES:", scores);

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
      frameCounts[category]++;

      const score = Number(face.attention_score);

      if (
        category !== "unknown" &&
        face.attention_score !== null &&
        face.attention_score !== undefined &&
        face.attention_score !== "" &&
        Number.isFinite(score)
      ) {
        frameScoreSum += score;
        frameScoreCount++;
      }
    });

    const assessedInFrame =
      frameCounts.attentive +
      frameCounts.possibly +
      frameCounts.distracted +
      frameCounts.drowsy;

    const frameAttention =
      assessedInFrame > 0
        ? ((frameCounts.attentive + frameCounts.possibly) /
            assessedInFrame) * 100
        : null;

    if (frameAttention !== null) {
      setHistory(old => [...old.slice(-19), frameAttention]);
    }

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
    alertSoundIntervalRef.current = null;

    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
    }

    alertTrackingRef.current = {};
    setActiveAlerts([]);
    busyRef.current = false;
    setCameraOn(false);
  }

  // =====================================================
  // START CAMERA
  // =====================================================

  async function startCamera() {
    try {
      setError("");

      unlockAudio();

      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Camera requires localhost or HTTPS.");
      }

      clearInterval(timerRef.current);
      clearTimeout(startTimeoutRef.current);

      if (streamRef.current) {
        streamRef.current.getTracks().forEach(track => track.stop());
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
      setResults(null);
      setAttentionPercentage(null);
      setCameraOn(true);

      if (video.readyState < 1) {
        await new Promise((resolve, reject) => {
          video.onloadedmetadata = resolve;
          video.onerror = () =>
            reject(new Error("Could not load camera stream."));
        });
      }

      await video.play();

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

      if (streamRef.current) {
        streamRef.current.getTracks().forEach(track => track.stop());
        streamRef.current = null;
      }

      setCameraOn(false);
    }
  }

  // =====================================================
  // CAPTURE CAMERA FRAME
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
    ) return;

    busyRef.current = true;

    try {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;

      const context = canvas.getContext("2d");
      context.drawImage(video, 0, 0, canvas.width, canvas.height);

      const blob = await new Promise(resolve => {
        canvas.toBlob(resolve, "image/jpeg", 0.85);
      });

      if (!blob) {
        throw new Error("Could not capture camera frame.");
      }

      const formData = new FormData();
      formData.append("file", blob, "camera.jpg");

      const response = await fetch(`${API}/analyze`, {
        method: "POST",
        body: formData
      });

      if (!response.ok) {
        throw new Error(await response.text());
      }

      const data = await response.json();

      console.log("WEBCAM API RESPONSE:", data);

      updateData(data, true);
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
  // UPLOAD MEDIA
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
    setAttentionPercentage(null);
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

      const endpoint = fileType === "video"
        ? "/analyze-video"
        : "/analyze";

      const response = await fetch(`${API}${endpoint}`, {
        method: "POST",
        body: formData
      });

      if (!response.ok) {
        throw new Error(await response.text());
      }

      const data = await response.json();

      console.log("UPLOAD API RESPONSE:", data);

      updateData(data);
      setBackend(true);

    } catch (err) {
      console.error("Upload analysis error:", err);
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

  function angleToPercent(value) {
    if (value === null || value === undefined || value === "") {
      return null;
    }

    const number = Number(value);
    if (!Number.isFinite(number)) return null;

    return Math.max(0, Math.min(100, ((number + 90) / 180) * 100));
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
  // DASHBOARD
  // =====================================================

  return (
    <div className="app">

      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">◎</div>
          <div>
            <h1>ClassVision<span>AI</span></h1>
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
            <span className="feed-tag">● LIVE ANALYSIS</span>
          </div>

          <div className="camera-frame">

            <video
              ref={videoRef}
              autoPlay
              muted
              playsInline
              className="live-camera-video"
              style={{
                display: cameraOn && fileType === "camera" ? "block" : "none",
                width: "100%",
                height: "100%",
                objectFit: "contain",
                background: "#050914"
              }}
            />

            {preview && fileType === "image" && (
              <img src={preview} alt="Classroom" />
            )}

            {preview && fileType === "video" && (
              <video src={preview} controls playsInline />
            )}

            {!cameraOn && !preview && (
              <div className="camera-placeholder">
                <div className="camera-symbol">◎</div>
                <h3>Classroom feed is waiting</h3>
                <p>Start the camera or upload classroom media</p>
              </div>
            )}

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
                  ) return null;

                  const emotion = face.emotion || "Unknown";
                  const category = getStatusCategory(face);

                  const displayStatus = {
                    attentive: "ATTENTIVE",
                    possibly: "POSSIBLY ATTENTIVE",
                    distracted: "DISTRACTED",
                    drowsy: "DROWSY",
                    unknown: "UNKNOWN"
                  }[category];

                  return (
                    <div
                      key={face.person_id ?? face.face_id ?? index}
                      className={`face-box ${getStatusClass(displayStatus, face)}`}
                      style={{
                        left: `${(x / imageWidth) * 100}%`,
                        top: `${(y / imageHeight) * 100}%`,
                        width: `${(w / imageWidth) * 100}%`,
                        height: `${(h / imageHeight) * 100}%`
                      }}
                    >
                      <span className="face-label">
                        {emotion.toUpperCase()} [
                        {face.emotion_confidence == null
                          ? "--"
                          : `${formatValue(face.emotion_confidence, 2)}%`}
                        ] · {displayStatus}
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

          <canvas ref={canvasRef} hidden />

          <div className="camera-controls">
            {!cameraOn ? (
              <button className="primary-btn" onClick={startCamera}>
                ▶ Start Camera
              </button>
            ) : (
              <button className="stop-btn" onClick={stopCamera}>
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

          {error && <div className="error-box">{error}</div>}

          {/* CLASSROOM ALERT CENTER */}

          <section
            className="info-panel"
            style={{
              marginTop: "20px",
              padding: "20px",
              border: "1px solid rgba(80, 150, 180, 0.25)"
            }}
          >
            <div className="panel-heading">
              <div>
                <span className="eyebrow">CLASSROOM SAFETY</span>
                <h3>Classroom Alert Center</h3>
              </div>

              <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
                <button
                  onClick={toggleSound}
                  style={{
                    padding: "9px 13px",
                    borderRadius: "8px",
                    border: "1px solid #36546b",
                    color: soundEnabled ? "#35d69b" : "#ed6c76",
                    background: "#142338",
                    cursor: "pointer"
                  }}
                >
                  {soundEnabled ? "🔊 Sound ON" : "🔇 Sound OFF"}
                </button>

                <button
                  onClick={clearAlertHistory}
                  style={{
                    padding: "9px 13px",
                    borderRadius: "8px",
                    border: "1px solid #36546b",
                    color: "#60a5fa",
                    background: "#142338",
                    cursor: "pointer"
                  }}
                >
                  Clear History
                </button>
              </div>
            </div>

            {/* ACTIVE NOTIFICATIONS */}

            <div style={{ marginTop: "22px" }}>
              <h4 style={{ marginBottom: "12px" }}>
                Active Notifications ({activeAlerts.length})
              </h4>

              {activeAlerts.length > 0 ? (
                <div style={{ display: "grid", gap: "10px" }}>
                  {activeAlerts.map(alert => (
                    <div
                      key={alert.id}
                      style={{
                        padding: "14px",
                        borderRadius: "10px",
                        borderLeft: `4px solid ${
                          alert.category === "drowsy"
                            ? "#ed6c76"
                            : "#ffad55"
                        }`,
                        background: alert.category === "drowsy"
                          ? "rgba(237,108,118,0.10)"
                          : "rgba(255,173,85,0.10)"
                      }}
                    >
                      <div
                        style={{
                          display: "flex",
                          justifyContent: "space-between",
                          gap: "10px",
                          flexWrap: "wrap"
                        }}
                      >
                        <strong
                          style={{
                            color: alert.category === "drowsy"
                              ? "#ed6c76"
                              : "#ffad55"
                          }}
                        >
                          {alert.title}
                        </strong>

                        <span style={{ fontSize: "12px", color: "#9eb3c8" }}>
                          {alert.time}
                        </span>
                      </div>

                      <p style={{ margin: "8px 0", color: "#d5e1ee" }}>
                        {alert.student}: {alert.message}
                      </p>

                      <span style={{ fontSize: "12px", color: "#9eb3c8" }}>
                        Continuous condition: {alert.duration ?? 0} seconds
                      </span>
                    </div>
                  ))}
                </div>
              ) : (
                <div
                  style={{
                    padding: "20px",
                    borderRadius: "10px",
                    background: "rgba(53,214,155,0.06)",
                    textAlign: "center",
                    color: "#35d69b"
                  }}
                >
                  No active alerts.
                </div>
              )}
            </div>

            {/* ALERT HISTORY */}

            <div style={{ marginTop: "22px" }}>
              <h4>Recent Alert History</h4>

              {alertHistory.length > 0 ? (
                <div style={{ display: "grid", gap: "8px", marginTop: "10px" }}>
                  {alertHistory.map(alert => (
                    <div
                      key={alert.id}
                      style={{
                        padding: "11px",
                        borderRadius: "8px",
                        background: "#101e30",
                        display: "flex",
                        justifyContent: "space-between",
                        gap: "10px",
                        flexWrap: "wrap"
                      }}
                    >
                      <span
                        style={{
                          color: alert.category === "drowsy"
                            ? "#ed6c76"
                            : "#ffad55"
                        }}
                      >
                        {alert.title} — {alert.student}
                      </span>

                      <span style={{ color: "#9eb3c8", fontSize: "12px" }}>
                        {alert.time}
                      </span>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="no-data" style={{ marginTop: "10px" }}>
                  No alerts generated yet.
                </p>
              )}
            </div>
          </section>

          {/* ATTENTION TREND */}

          <div className="trend-panel">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">PERFORMANCE</span>
                <h3>Attention Trend</h3>
              </div>
              <span className="small-tag">LATEST SAMPLES</span>
            </div>

            <div className="trend-graph">
              {history.length ? (
                history.map((value, index) => (
                  <div className="trend-column" key={index}>
                    <div
                      className="trend-bar"
                      style={{
                        height: `${Math.max(3, Math.min(100, value))}%`
                      }}
                      title={`${value.toFixed(1)}%`}
                    />
                  </div>
                ))
              ) : (
                <p className="no-data">Waiting for analysis data...</p>
              )}
            </div>
          </div>

          {/* UDL TEACHING RECOMMENDATIONS */}

          <div className="udl-section">
            <h2>UDL Teaching Recommendations</h2>
            <p>AI-assisted inclusive teaching suggestions</p>

            {udlRecommendations.length === 0 ? (
              <p>No recommendations available yet.</p>
            ) : (
              udlRecommendations.map((item, index) => (
                <div className="udl-card" key={index}>
                  <span>{item.principle}</span>
                  <h3>{item.title}</h3>
                  <p>{item.message}</p>

                  <ul>
                    {(item.suggestions || []).map((suggestion, i) => (
                      <li key={i}>{suggestion}</li>
                    ))}
                  </ul>
                </div>
              ))
            )}
          </div>

        </section>

        {/* RIGHT ANALYTICS */}

        <aside className="analytics">

          {/* ATTENTION SCORE */}

          <section className="focus-panel">
            <div className="focus-heading">
              <div className="focus-icon">◎</div>
              <div>
                <span className="eyebrow">CLASS ATTENTION</span>
                <h3>Attention Score</h3>
              </div>
            </div>

            <div className="focus-number">
              {attention_percentage === null
                ? "--"
                : Number(attention_percentage).toFixed(1)}
              <small>%</small>
            </div>

            <div className="progress-track">
              <div
                style={{
                  width: `${Math.max(
                    0,
                    Math.min(100, Number(attention_percentage) || 0)
                  )}%`
                }}
              />
            </div>

            <div className="focus-footer">
              <span>Fully attentive students</span>
              <strong>{focused} / {assessedStudents}</strong>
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
              <span className="metric-caption">Eye openness</span>
            </div>

            <div className="metric-card">
              <span className="metric-icon">◌</span>
              <strong>{totalPeople}</strong>
              <small>PEOPLE</small>
              <span className="metric-caption">YOLO detected</span>
            </div>

            <div className="metric-card">
              <span className="metric-icon">◎</span>
              <strong>
                {sessionEngagement == null
                  ? "--"
                  : `${sessionEngagement.toFixed(1)}%`}
              </strong>
              <small>ENGAGEMENT</small>
              <span className="metric-caption">Average visual score</span>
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
              <strong>{firstFace.gaze_direction || "--"}</strong>
            </div>

            <div className="position-row">
              <span>Head direction</span>
              <strong>{firstFace.head_direction || "--"}</strong>
            </div>

            <div className="position-row">
              <span>Eye status</span>
              <strong>{firstFace.eye_status || "--"}</strong>
            </div>

            <div className="position-row">
              <span>Possible yawn</span>
              <strong>
                {firstFace.possible_yawn ? "Detected" : "Not detected"}
              </strong>
            </div>

            {[
              ["YAW", pose.yaw ?? firstFace.yaw],
              ["PITCH", pose.pitch ?? firstFace.pitch],
              ["ROLL", pose.roll ?? firstFace.roll]
            ].map(([label, value]) => {
              const markerPosition = angleToPercent(value);

              return (
                <div className="pose-row" key={label}>
                  <span>{label}</span>

                  <div className="pose-track" style={{ position: "relative" }}>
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

                  <strong>{formatValue(value, 1)}°</strong>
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
                <ResponsiveContainer width="100%" height={300}>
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
              <span className="eyebrow">INDIVIDUAL ANALYSIS</span>
              <h3>Student Attention Details</h3>
            </div>
            <span className="small-tag">{faces.length} FACES</span>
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

                    const displayStatus = {
                      attentive: "Attentive",
                      possibly: "Possibly attentive",
                      distracted: "Distracted",
                      drowsy: "Drowsy",
                      unknown: "Unknown"
                    }[category];

                    return (
                      <tr key={face.person_id ?? face.face_id ?? index}>
                        <td>
                          Person {face.person_id ?? index + 1}
                        </td>

                        <td>{face.emotion || "--"}</td>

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

                        <td>{face.head_direction || "--"}</td>
                        <td>{face.eye_status || "--"}</td>
                        <td>{face.blink_count ?? 0}</td>

                        <td>
                          {face.possible_yawn ? "Possible yawn" : "No"}
                        </td>

                        <td>
                          {face.emotion_confidence == null
                            ? "--"
                            : `${formatValue(face.emotion_confidence, 2)}%`}
                        </td>
                      </tr>
                    );
                  })
                ) : (
                  <tr>
                    <td colSpan="8" className="no-data">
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
