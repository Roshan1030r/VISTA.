import React, { useState, useEffect } from 'react';
import { ShieldCheck, AlertTriangle, Hand } from 'lucide-react';
import heroFeedImg from '../assets/vista-hero-feed.jpg';
import { VISION_PRESETS } from '../data/vistaData';
import './VisionPreview.css';

// MediaPipe 21-point hand landmark coordinates calibrated to vista-hero-feed.jpg (1000x562.5 viewBox)
const HAND_LANDMARKS = [
  [312, 374], // 0: Wrist
  [355, 360], // 1: Thumb CMC
  [378, 338], // 2: Thumb MCP
  [398, 310], // 3: Thumb IP
  [426, 271], // 4: Thumb Tip
  [352, 266], // 5: Index MCP
  [358, 222], // 6: Index PIP
  [361, 192], // 7: Index DIP
  [364, 176], // 8: Index Tip
  [324, 258], // 9: Middle MCP
  [322, 210], // 10: Middle PIP
  [320, 180], // 11: Middle DIP
  [319, 163], // 12: Middle Tip
  [298, 266], // 13: Ring MCP
  [292, 220], // 14: Ring PIP
  [288, 194], // 15: Ring DIP
  [285, 180], // 16: Ring Tip
  [276, 282], // 17: Pinky MCP
  [264, 250], // 18: Pinky PIP
  [256, 232], // 19: Pinky DIP
  [246, 218], // 20: Pinky Tip
];

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17],
];

// Pose skeleton coordinates aligned to the engineer's upper body in vista-hero-feed.jpg
const POSE_NODES = [
  [538, 206], // 0: Face center
  [504, 174], // 1: Right eye
  [568, 168], // 2: Left eye
  [456, 346], // 3: Right shoulder
  [725, 365], // 4: Left shoulder
  [312, 542], // 5: Right elbow
  [312, 374], // 6: Right wrist (connects cleanly to hand landmark 0)
  [770, 542], // 7: Left elbow
  [580, 535], // 8: Torso lower anchor
];

const POSE_EDGES = [
  [1, 0], [2, 0], [0, 3], [0, 4],
  [3, 4], [3, 5], [5, 6],
  [4, 7], [3, 8], [4, 8],
];

/**
 * Futuristic Computer Vision monitoring UI preview (visual demonstration with configurable demo states).
 */
export default function VisionPreview() {
  const [presetIdx, setPresetIdx] = useState(0);
  const [clockText, setClockText] = useState(() =>
    new Date().toLocaleTimeString('en-GB', { hour12: false })
  );

  const activePreset = VISION_PRESETS[presetIdx];
  const isSuspicious = activePreset.behavior === 'SUSPICIOUS';

  useEffect(() => {
    const timer = setInterval(() => {
      setClockText(new Date().toLocaleTimeString('en-GB', { hour12: false }));
    }, 1000);
    return () => clearInterval(timer);
  }, []);

  const strokePrimary = isSuspicious ? '#F87171' : '#00B4FF';
  const handColor = activePreset.id === 'index-point' ? '#38BDF8' : '#10B981';

  return (
    <div
      className={`vision-card ${isSuspicious ? 'vision-card--alert' : ''}`}
      aria-label="VISTA Computer Vision Monitoring Visual Preview"
    >
      {/* Top camera telemetry header */}
      <div className="vision-card__topbar">
        <div className="vision-card__cam-id">
          <span className="vision-card__rec-dot" />
          <span>REC &nbsp;CAM-01 — WORKSPACE</span>
        </div>
        <div className="vision-card__live-group">
          <span className="vision-card__preview-tag">UI PREVIEW</span>
          <span className="vision-card__live-pill">LIVE</span>
          <span className="vision-card__clock">{clockText}</span>
        </div>
      </div>

      {/* Main Camera Viewport + CV Overlays */}
      <div className="vision-card__viewport">
        <img
          src={heroFeedImg}
          alt="Simulated webcam interface showing a user performing an open-palm hand gesture with hand landmarks and pose skeleton overlay"
          className="vision-card__img"
        />

        <div className="vision-card__scanline" />

        {/* Status labels */}
        <div className="vision-badge vision-badge--hand">
          <Hand size={12} />
          <span>{activePreset.bboxLabel}</span>
        </div>

        <div
          className={`vision-badge ${
            isSuspicious ? 'vision-badge--pose-alert' : 'vision-badge--pose-normal'
          }`}
        >
          {isSuspicious ? <AlertTriangle size={12} /> : <ShieldCheck size={12} />}
          <span>{activePreset.behavior}: {activePreset.poseLabel}</span>
        </div>

        {/* SVG Landmarks, Pose Skeleton & Corner Bounding Brackets */}
        <svg
          className="vision-card__svg"
          viewBox="0 0 1000 562.5"
          preserveAspectRatio="xMidYMid slice"
          aria-hidden="true"
        >
          {/* Hand Bounding Box */}
          <rect
            x="222"
            y="142"
            width="222"
            height="268"
            rx="8"
            fill={isSuspicious ? 'rgba(239, 68, 68, 0.06)' : 'rgba(16, 185, 129, 0.06)'}
            stroke={handColor}
            strokeWidth="2"
            strokeDasharray="6 4"
          />

          {/* Hand Corner Brackets */}
          <path d="M222 164 V142 H244" stroke={handColor} strokeWidth="3.2" fill="none" />
          <path d="M422 142 H444 V164" stroke={handColor} strokeWidth="3.2" fill="none" />
          <path d="M222 388 V410 H244" stroke={handColor} strokeWidth="3.2" fill="none" />
          <path d="M422 410 H444 V388" stroke={handColor} strokeWidth="3.2" fill="none" />

          {/* Person Pose Bounding Box */}
          <rect
            x="448"
            y="46"
            width="368"
            height="498"
            rx="10"
            fill={isSuspicious ? 'rgba(239, 68, 68, 0.08)' : 'rgba(0, 180, 255, 0.04)'}
            stroke={strokePrimary}
            strokeWidth="1.8"
          />
          <path d="M448 74 V46 H476" stroke={strokePrimary} strokeWidth="3.2" fill="none" />
          <path d="M788 46 H816 V74" stroke={strokePrimary} strokeWidth="3.2" fill="none" />

          {/* Pose Estimation Skeleton Lines */}
          {POSE_EDGES.map(([a, b], i) => (
            <line
              key={`pose-${i}`}
              x1={POSE_NODES[a][0]}
              y1={POSE_NODES[a][1]}
              x2={POSE_NODES[b][0]}
              y2={POSE_NODES[b][1]}
              stroke={strokePrimary}
              strokeWidth="2.2"
              strokeOpacity="0.72"
            />
          ))}

          {/* Pose Keypoints */}
          {POSE_NODES.map(([cx, cy], i) => (
            <g key={`pnode-${i}`}>
              <circle cx={cx} cy={cy} r="6.5" fill={strokePrimary} fillOpacity="0.25" />
              <circle cx={cx} cy={cy} r="3.2" fill="#FFFFFF" stroke={strokePrimary} strokeWidth="1.5" />
            </g>
          ))}

          {/* Hand Landmark Connections (21-point topology) */}
          {HAND_CONNECTIONS.map(([a, b], i) => {
            const highlighted =
              activePreset.id === 'index-point' ? a >= 5 && b <= 8 : true;
            return (
              <line
                key={`hc-${i}`}
                x1={HAND_LANDMARKS[a][0]}
                y1={HAND_LANDMARKS[a][1]}
                x2={HAND_LANDMARKS[b][0]}
                y2={HAND_LANDMARKS[b][1]}
                stroke={highlighted ? '#00B4FF' : '#64748B'}
                strokeWidth={highlighted ? '2.4' : '1.4'}
                strokeOpacity={highlighted ? '0.92' : '0.45'}
              />
            );
          })}

          {/* Hand Landmark Joint Nodes */}
          {HAND_LANDMARKS.map(([cx, cy], idx) => {
            const isTip = idx === 4 || idx === 8 || idx === 12 || idx === 16 || idx === 20;
            const highlightTip =
              activePreset.id === 'index-point' && idx === 8;
            return (
              <circle
                key={`hl-${idx}`}
                cx={cx}
                cy={cy}
                r={highlightTip ? 6 : isTip ? 4.5 : 3.2}
                fill={highlightTip ? '#38BDF8' : isTip ? '#10B981' : '#FFFFFF'}
                stroke="#0B1426"
                strokeWidth="1.2"
              />
            );
          })}
        </svg>
      </div>

      {/* Dark Translucent Telemetry Overlay Strip */}
      <div className="vision-card__hud">
        <div className="vision-hud__item">
          <span className="vision-hud__key">STATUS</span>
          <span className="vision-hud__val vision-hud__val--live">LIVE</span>
        </div>
        <div className="vision-hud__item">
          <span className="vision-hud__key">GESTURE</span>
          <span className="vision-hud__val">{activePreset.gesture}</span>
        </div>
        <div className="vision-hud__item">
          <span className="vision-hud__key">BEHAVIOR</span>
          <span
            className={`vision-hud__val ${
              isSuspicious ? 'vision-hud__val--alert' : 'vision-hud__val--normal'
            }`}
          >
            {activePreset.behavior}
          </span>
        </div>
        <div className="vision-hud__item">
          <span className="vision-hud__key">CONFIDENCE</span>
          <span className="vision-hud__val">{activePreset.confidenceDemo}</span>
        </div>
        <div className="vision-hud__item">
          <span className="vision-hud__key">FPS</span>
          <span className="vision-hud__val">{activePreset.fpsDemo}</span>
        </div>
      </div>

      {/* Interactive Visual Preview State Switcher */}
      <div className="vision-card__controls">
        <span className="vision-card__preset-label">
          Preview Mode: {activePreset.actionMapped}
        </span>
        <div className="vision-card__presets" role="group" aria-label="Simulated Vision States">
          {VISION_PRESETS.map((preset, idx) => {
            const active = idx === presetIdx;
            const alertClass =
              active && preset.behavior === 'SUSPICIOUS'
                ? 'vision-preset-btn--alert-active'
                : active
                  ? 'vision-preset-btn--active'
                  : '';
            return (
              <button
                key={preset.id}
                type="button"
                className={`vision-preset-btn ${alertClass}`}
                onClick={() => setPresetIdx(idx)}
              >
                {preset.tabLabel}
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
