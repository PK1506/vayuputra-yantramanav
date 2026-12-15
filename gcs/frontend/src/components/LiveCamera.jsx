import { useCallback, useEffect, useRef, useState } from "react";

const STREAM_TIMEOUT_MS = 6000;

function formatWebcamError(error) {
  const name = error?.name || "";
  if (name === "NotAllowedError" || name === "PermissionDeniedError") {
    return "CAMERA PERMISSION DENIED — ALLOW CAMERA ACCESS IN BROWSER";
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return "CAMERA UNAVAILABLE — NO WEBCAM DEVICE DETECTED";
  }
  if (name === "NotReadableError" || name === "TrackStartError") {
    return "CAMERA BUSY — CLOSE OTHER APPS USING THE WEBCAM";
  }
  if (name === "SecurityError") {
    return "CAMERA BLOCKED — REQUIRES LOCALHOST OR HTTPS CONTEXT";
  }
  return error?.message
    ? `CAMERA UNAVAILABLE — ${error.message.toUpperCase()}`
    : "CAMERA UNAVAILABLE — UNABLE TO ACCESS WEBCAM";
}

export default function LiveCamera({
  apiBase = "http://127.0.0.1:8000",
  streamUrl: customStreamUrl = "",
  sourceMode: controlledSourceMode,
  onSourceChange,
  room = "-",
  door = "-",
  heading = 0,
  detectedSurvivors = [],
  aiPreview = "",
  aiDetections = [],
  aiLoading = false,
  aiError = "",
  onUploadImage,
  onClearImage,
}) {
  const [internalSourceMode, setInternalSourceMode] = useState("GAZEBO"); // "GAZEBO" | "WEBCAM"
  const sourceMode = controlledSourceMode ?? internalSourceMode;

  // Gazebo MJPEG stream state
  const [streamStatus, setStreamStatus] = useState("CONNECTING");
  const [streamAttempt, setStreamAttempt] = useState(0);
  const [streamMessage, setStreamMessage] = useState(
    "CONNECTING TO /api/camera/stream"
  );

  // Laptop webcam state
  const [webcamStatus, setWebcamStatus] = useState("DISCONNECTED"); // "DISCONNECTED" | "CONNECTING" | "CONNECTED"
  const [webcamMessage, setWebcamMessage] = useState(
    "WEBCAM STANDBY — CLICK START CAMERA"
  );
  const [webcamError, setWebcamError] = useState("");

  const webcamVideoRef = useRef(null);
  const webcamStreamRef = useRef(null);
  const webcamRequestIdRef = useRef(0);
  const isMountedRef = useRef(true);

  const normalizedApiBase = apiBase.replace(/\/+$/, "");
  const baseStreamUrl =
    customStreamUrl || `${normalizedApiBase}/api/camera/stream`;
  const separator = baseStreamUrl.includes("?") ? "&" : "?";
  const streamUrl = `${baseStreamUrl}${separator}t=${streamAttempt}`;

  const stopWebcamTracks = useCallback((nextMessage = "WEBCAM STOPPED") => {
    webcamRequestIdRef.current += 1;

    const stream = webcamStreamRef.current;
    if (stream) {
      stream.getTracks().forEach((track) => track.stop());
      webcamStreamRef.current = null;
    }

    if (webcamVideoRef.current) {
      webcamVideoRef.current.srcObject = null;
    }

    if (isMountedRef.current) {
      setWebcamStatus("DISCONNECTED");
      setWebcamMessage(nextMessage);
    }
  }, []);

  // Stop all webcam tracks on unmount
  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      webcamRequestIdRef.current += 1;
      const stream = webcamStreamRef.current;
      if (stream) {
        stream.getTracks().forEach((track) => track.stop());
        webcamStreamRef.current = null;
      }
    };
  }, []);

  // Gazebo MJPEG connection timeout
  useEffect(() => {
    if (sourceMode !== "GAZEBO" || aiPreview || streamStatus !== "CONNECTING") {
      return undefined;
    }

    const timeoutId = setTimeout(() => {
      setStreamStatus("DISCONNECTED");
      setStreamMessage("STREAM UNAVAILABLE — CHECK BACKEND & GAZEBO CAMERA");
    }, STREAM_TIMEOUT_MS);

    return () => clearTimeout(timeoutId);
  }, [sourceMode, aiPreview, streamStatus, streamAttempt]);

  // Attach active MediaStream whenever the webcam <video> mounts (e.g. after clearing AI image)
  useEffect(() => {
    if (
      sourceMode === "WEBCAM" &&
      !aiPreview &&
      webcamStatus === "CONNECTED" &&
      webcamVideoRef.current &&
      webcamStreamRef.current
    ) {
      const video = webcamVideoRef.current;
      if (video.srcObject !== webcamStreamRef.current) {
        video.srcObject = webcamStreamRef.current;
      }
      video.play().catch(() => {});
    }
  }, [sourceMode, aiPreview, webcamStatus]);

  async function startWebcam() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setWebcamStatus("DISCONNECTED");
      setWebcamError("WEBCAM API UNAVAILABLE IN THIS BROWSER");
      setWebcamMessage("CAMERA DISCONNECTED");
      return;
    }

    // Stop any previous stream before starting a new one
    if (webcamStreamRef.current) {
      webcamStreamRef.current.getTracks().forEach((track) => track.stop());
      webcamStreamRef.current = null;
    }

    const requestId = ++webcamRequestIdRef.current;
    setWebcamError("");
    setWebcamStatus("CONNECTING");
    setWebcamMessage("REQUESTING WEBCAM PERMISSION...");

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: true,
        audio: false,
      });

      // Ignore if component unmounted, stopped, or switched mode while waiting
      if (!isMountedRef.current || requestId !== webcamRequestIdRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }

      webcamStreamRef.current = stream;

      stream.getVideoTracks().forEach((track) => {
        track.onended = () => {
          if (
            isMountedRef.current &&
            webcamStreamRef.current === stream
          ) {
            stopWebcamTracks("WEBCAM DISCONNECTED");
          }
        };
      });

      setWebcamStatus("CONNECTED");
      setWebcamMessage("LAPTOP WEBCAM ACTIVE");
    } catch (error) {
      if (!isMountedRef.current || requestId !== webcamRequestIdRef.current) {
        return;
      }
      const message = formatWebcamError(error);
      setWebcamStatus("DISCONNECTED");
      setWebcamError(message);
      setWebcamMessage(message);
    }
  }

  function handleStopWebcam() {
    setWebcamError("");
    stopWebcamTracks("WEBCAM STOPPED — CLICK START CAMERA");
  }

  function handleSelectSource(nextMode) {
    if (nextMode === sourceMode) return;

    if (nextMode === "GAZEBO") {
      setWebcamError("");
      stopWebcamTracks("WEBCAM STANDBY — CLICK START CAMERA");
      setStreamStatus("CONNECTING");
      setStreamMessage("CONNECTING TO /api/camera/stream");
      setStreamAttempt((prev) => prev + 1);
    }

    if (onSourceChange) {
      onSourceChange(nextMode);
    }
    if (controlledSourceMode === undefined) {
      setInternalSourceMode(nextMode);
    }
  }

  function handleRetryStream() {
    setStreamStatus("CONNECTING");
    setStreamMessage("CONNECTING TO /api/camera/stream");
    setStreamAttempt((prev) => prev + 1);
  }

  function handleStreamLoad() {
    setStreamStatus("LIVE");
    setStreamMessage("GAZEBO / ROS 2 MJPEG STREAM ACTIVE");
  }

  function handleStreamError() {
    setStreamStatus("DISCONNECTED");
    setStreamMessage("STREAM DISCONNECTED — UNABLE TO REACH /api/camera/stream");
  }

  const isWebcam = sourceMode === "WEBCAM";

  const dotClass = aiPreview
    ? "cyan"
    : isWebcam
      ? webcamStatus === "CONNECTED"
        ? "green"
        : webcamStatus === "CONNECTING"
          ? "amber"
          : "red"
      : streamStatus === "LIVE"
        ? "green"
        : streamStatus === "CONNECTING"
          ? "amber"
          : "red";

  const statusBadgeClass = aiPreview
    ? "stream-badge live"
    : isWebcam
      ? webcamStatus === "CONNECTED"
        ? "stream-badge live"
        : webcamStatus === "CONNECTING"
          ? "stream-badge connecting"
          : "stream-badge disconnected"
      : `stream-badge ${streamStatus.toLowerCase()}`;

  const statusBadgeText = aiPreview
    ? "IMAGE TEST"
    : isWebcam
      ? webcamStatus === "CONNECTED"
        ? "CAMERA CONNECTED"
        : webcamStatus === "CONNECTING"
          ? "CONNECTING"
          : "CAMERA DISCONNECTED"
      : streamStatus;

  const latestSurvivor =
    detectedSurvivors.length > 0
      ? detectedSurvivors[detectedSurvivors.length - 1]
      : null;

  return (
    <section className="panel camera-panel" id="camera-panel">
      <div className="panel-header">
        <div>
          <span className={`live-dot ${dotClass}`} />
          <strong>LIVE CAMERA</strong>
        </div>

        <div className="camera-badges">
          <span>
            {aiPreview ? "YOLO AI" : isWebcam ? "WEBCAM TEST" : "GAZEBO FPV"}
          </span>
          <span className={statusBadgeClass}>{statusBadgeText}</span>
        </div>
      </div>

      <div className="camera-source-bar" role="group" aria-label="Camera source">
        <button
          type="button"
          className={`source-tab ${sourceMode === "GAZEBO" ? "active" : ""}`}
          onClick={() => handleSelectSource("GAZEBO")}
        >
          GAZEBO CAMERA
        </button>

        <button
          type="button"
          className={`source-tab ${sourceMode === "WEBCAM" ? "active" : ""}`}
          onClick={() => handleSelectSource("WEBCAM")}
        >
          LAPTOP WEBCAM
        </button>
      </div>

      <div className="ai-upload-controls">
        <label className="ai-upload-button">
          {aiLoading ? "ANALYZING..." : "UPLOAD TEST IMAGE"}
          <input
            type="file"
            accept="image/*"
            hidden
            disabled={aiLoading}
            onChange={(event) => {
              const file = event.target.files?.[0];
              if (file && onUploadImage) onUploadImage(file);
              event.target.value = "";
            }}
          />
        </label>

        {aiPreview ? (
          <button
            type="button"
            className="ai-clear-button"
            onClick={() => {
              if (sourceMode === "GAZEBO") {
                setStreamStatus("CONNECTING");
                setStreamMessage("CONNECTING TO /api/camera/stream");
                setStreamAttempt((prev) => prev + 1);
              }
              if (onClearImage) onClearImage();
            }}
          >
            CLEAR IMAGE
          </button>
        ) : isWebcam ? (
          <div className="webcam-controls">
            <button
              type="button"
              className="webcam-start-button"
              onClick={startWebcam}
              disabled={
                webcamStatus === "CONNECTED" || webcamStatus === "CONNECTING"
              }
            >
              {webcamStatus === "CONNECTING" ? "STARTING..." : "START CAMERA"}
            </button>
            <button
              type="button"
              className="webcam-stop-button"
              onClick={handleStopWebcam}
              disabled={webcamStatus === "DISCONNECTED"}
            >
              STOP CAMERA
            </button>
          </div>
        ) : (
          <button
            type="button"
            className="camera-retry-button"
            onClick={handleRetryStream}
            disabled={streamStatus === "CONNECTING"}
          >
            {streamStatus === "CONNECTING" ? "CONNECTING..." : "RETRY STREAM"}
          </button>
        )}
      </div>

      {(aiError || (isWebcam && !aiPreview && webcamError)) && (
        <div className="ai-error">
          {aiError || webcamError}
        </div>
      )}

      <div className="camera-view">
        {aiPreview ? (
          <div className="ai-image-stage">
            <img
              src={aiPreview}
              alt="Uploaded image for YOLO person detection"
            />

            {aiDetections.map((detection, index) => {
              const imageWidth = detection.image_width;
              const imageHeight = detection.image_height;

              return (
                <div
                  key={index}
                  className="ai-detection-box"
                  style={{
                    left: `${(detection.bbox.x1 / imageWidth) * 100}%`,
                    top: `${(detection.bbox.y1 / imageHeight) * 100}%`,
                    width: `${((detection.bbox.x2 - detection.bbox.x1) / imageWidth) * 100}%`,
                    height: `${((detection.bbox.y2 - detection.bbox.y1) / imageHeight) * 100}%`,
                  }}
                >
                  <span>
                    PERSON {(detection.confidence * 100).toFixed(1)}%
                  </span>
                </div>
              );
            })}
          </div>
        ) : isWebcam ? (
          <>
            {webcamStatus === "CONNECTED" ? (
              <>
                <video
                  ref={webcamVideoRef}
                  className="camera-webcam-video"
                  autoPlay
                  muted
                  playsInline
                />
                <div className="camera-crosshair live-overlay">
                  <span />
                  <span />
                </div>
              </>
            ) : (
              <div className="camera-fallback">
                <div className="camera-grid" />
                <div className="camera-horizon" />
                <div className="camera-crosshair">
                  <span />
                  <span />
                </div>

                <div className="camera-fallback-card">
                  <span
                    className={`fallback-state ${
                      webcamStatus === "CONNECTING"
                        ? "connecting"
                        : "disconnected"
                    }`}
                  >
                    {webcamStatus === "CONNECTING"
                      ? "CONNECTING WEBCAM"
                      : "CAMERA DISCONNECTED"}
                  </span>
                  <p>{webcamMessage}</p>
                  <small>SOURCE: LOCAL LAPTOP WEBCAM (getUserMedia)</small>
                  {webcamStatus === "DISCONNECTED" && (
                    <button
                      type="button"
                      className="webcam-start-button"
                      onClick={startWebcam}
                    >
                      ▶ START CAMERA
                    </button>
                  )}
                </div>
              </div>
            )}
          </>
        ) : (
          <>
            {streamStatus !== "DISCONNECTED" && (
              <img
                key={streamAttempt}
                src={streamUrl}
                alt="Live UAV MJPEG camera feed"
                className={`camera-stream-img ${
                  streamStatus === "LIVE" ? "visible" : "hidden"
                }`}
                onLoad={handleStreamLoad}
                onError={handleStreamError}
              />
            )}

            {streamStatus !== "LIVE" && (
              <div className="camera-fallback">
                <div className="camera-grid" />
                <div className="camera-horizon" />
                <div className="camera-crosshair">
                  <span />
                  <span />
                </div>

                <div className="camera-fallback-card">
                  <span
                    className={`fallback-state ${streamStatus.toLowerCase()}`}
                  >
                    {streamStatus === "CONNECTING"
                      ? "CONNECTING TO VIDEO FEED"
                      : "VIDEO FEED DISCONNECTED"}
                  </span>
                  <p>{streamMessage}</p>
                  <small>ENDPOINT: {baseStreamUrl}</small>
                  {streamStatus === "DISCONNECTED" && (
                    <button
                      type="button"
                      className="camera-retry-button"
                      onClick={handleRetryStream}
                    >
                      ↻ RECONNECT STREAM
                    </button>
                  )}
                </div>
              </div>
            )}

            {streamStatus === "LIVE" && (
              <>
                <div className="camera-crosshair live-overlay">
                  <span />
                  <span />
                </div>
                {latestSurvivor && (
                  <div className="target-box">
                    <span>
                      {latestSurvivor.id} {latestSurvivor.confidence}%
                    </span>
                  </div>
                )}
              </>
            )}
          </>
        )}

        <div className="camera-status">
          <strong>
            {aiPreview
              ? `${aiDetections.length} PERSON(S) DETECTED`
              : isWebcam
                ? webcamStatus === "CONNECTED"
                  ? "CAMERA CONNECTED — LAPTOP WEBCAM"
                  : webcamStatus === "CONNECTING"
                    ? "WEBCAM CONNECTING"
                    : "CAMERA DISCONNECTED"
                : streamStatus === "LIVE"
                  ? room !== "-"
                    ? `LIVE FPV — ROOM ${room}`
                    : "LIVE FPV STREAM"
                  : `CAMERA ${streamStatus}`}
          </strong>
          <small>
            {aiPreview
              ? "YOLOv11 IMAGE ANALYSIS"
              : isWebcam
                ? `${webcamStatus === "CONNECTED" ? "CAMERA CONNECTED" : webcamStatus === "CONNECTING" ? "CONNECTING" : "CAMERA DISCONNECTED"} · TEST MODE · HDG ${Math.round(heading)}°`
                : `${streamStatus} · ROOM ${room || "-"} · DOOR ${door || "-"} · HDG ${Math.round(heading)}°`}
          </small>
        </div>

        <div className="camera-bottom">
          <span>
            {aiPreview
              ? "AI IMAGE"
              : isWebcam
                ? "LAPTOP WEBCAM"
                : "MJPEG STREAM"}
          </span>
          <span>{aiLoading ? "PROCESSING" : "YOLOv11"}</span>
          <span>
            {aiPreview
              ? `${aiDetections.length} DETECTIONS`
              : isWebcam
                ? webcamStatus === "CONNECTED"
                  ? "LIVE WEBCAM"
                  : "CAMERA DISCONNECTED"
                : streamStatus === "LIVE"
                  ? "LIVE VIDEO"
                  : streamStatus}
          </span>
        </div>
      </div>
    </section>
  );
}