const BASE = '/api';

async function apiRequest(path, options = {}) {
  const response = await fetch(`${BASE}${path}`, {
    credentials: 'include',
    ...options,
  });

  if (options.rawResponse) {
    if (!response.ok) {
      let msg = 'Request failed.';
      try {
        const errBody = await response.json();
        msg = errBody?.detail || msg;
      } catch {
        // ignore parse failure
      }
      throw new Error(msg);
    }
    return response;
  }

  let data = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok) {
    let message = 'Request failed.';
    if (data && typeof data.detail === 'string') {
      message = data.detail;
    } else if (data && Array.isArray(data.detail) && data.detail.length > 0) {
      message = data.detail[0]?.msg?.replace(/^Value error,\s*/i, '') || message;
    }
    const err = new Error(message);
    err.status = response.status;
    throw err;
  }
  return data;
}

export function getOverview() {
  return apiRequest('/dashboard/overview');
}

export function getModelStatus() {
  return apiRequest('/detection/model-status');
}

export function reloadModel() {
  return apiRequest('/detection/model/reload', { method: 'POST' });
}

export function uploadModelWeights(file) {
  const form = new FormData();
  form.append('file', file);
  return apiRequest('/detection/model/upload', {
    method: 'POST',
    body: form,
  });
}

export function detectFrame(payload) {
  return apiRequest('/detection/frame', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function listCameras() {
  return apiRequest('/cameras');
}

export function createCamera(payload) {
  return apiRequest('/cameras', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function updateCamera(cameraId, payload) {
  return apiRequest(`/cameras/${encodeURIComponent(cameraId)}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function deleteCamera(cameraId) {
  return apiRequest(`/cameras/${encodeURIComponent(cameraId)}`, {
    method: 'DELETE',
  });
}

export function connectCamera(cameraId) {
  return apiRequest(`/cameras/${encodeURIComponent(cameraId)}/connect`, { method: 'POST' });
}

export function disconnectCamera(cameraId) {
  return apiRequest(`/cameras/${encodeURIComponent(cameraId)}/disconnect`, { method: 'POST' });
}

export function startCameraDetection(cameraId) {
  return apiRequest(`/cameras/${encodeURIComponent(cameraId)}/detection/start`, {
    method: 'POST',
  });
}

export function stopCameraDetection(cameraId) {
  return apiRequest(`/cameras/${encodeURIComponent(cameraId)}/detection/stop`, {
    method: 'POST',
  });
}

export function getCameraTelemetry(cameraId) {
  return apiRequest(`/cameras/${encodeURIComponent(cameraId)}/telemetry`);
}

export function getCameraStreamUrl(cameraId) {
  return `${BASE}/cameras/${encodeURIComponent(cameraId)}/stream`;
}

export function listViolations(filters = {}) {
  const params = new URLSearchParams();
  Object.entries(filters).forEach(([k, v]) => {
    if (v !== undefined && v !== null && String(v).trim() !== '') {
      params.set(k, String(v));
    }
  });
  const qs = params.toString();
  return apiRequest(`/violations${qs ? `?${qs}` : ''}`);
}

export function updateViolationStatus(violationId, status) {
  return apiRequest(`/violations/${encodeURIComponent(violationId)}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ status }),
  });
}

export function deleteViolation(violationId) {
  return apiRequest(`/violations/${encodeURIComponent(violationId)}`, {
    method: 'DELETE',
  });
}

export function getViolationImageUrl(violationId, download = false) {
  return `${BASE}/violations/${encodeURIComponent(violationId)}/image${download ? '?download=1' : ''}`;
}

export function getAnalyticsSummary(period = 'daily') {
  return apiRequest(`/analytics/summary?period=${encodeURIComponent(period)}`);
}

export async function downloadReportFile(format, period) {
  const ext = format === 'pdf' ? 'pdf' : 'csv';
  const res = await apiRequest(
    `/reports/export/${ext}?period=${encodeURIComponent(period)}`,
    { rawResponse: true }
  );
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `vista_helmet_report_${period}.${ext}`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export function listNotifications() {
  return apiRequest('/notifications');
}

export function markNotificationRead(ntfId) {
  return apiRequest(`/notifications/${encodeURIComponent(ntfId)}/read`, { method: 'POST' });
}

export function markAllNotificationsRead() {
  return apiRequest('/notifications/read-all', { method: 'POST' });
}

export function deleteNotification(ntfId) {
  return apiRequest(`/notifications/${encodeURIComponent(ntfId)}`, { method: 'DELETE' });
}

export function getSettings() {
  return apiRequest('/settings');
}

export function updateSettings(payload) {
  return apiRequest('/settings', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function listRecordings() {
  return apiRequest('/recordings');
}

export function uploadRecording(formData) {
  return apiRequest('/recordings/upload', {
    method: 'POST',
    body: formData,
  });
}

export function getRecordingVideoUrl(recordingId, download = false) {
  return `${BASE}/recordings/${encodeURIComponent(recordingId)}/video${download ? '?download=1' : ''}`;
}

export function deleteRecording(recordingId) {
  return apiRequest(`/recordings/${encodeURIComponent(recordingId)}`, {
    method: 'DELETE',
  });
}

export function listPhotos() {
  return apiRequest('/photos');
}

export function capturePhoto(payload) {
  return apiRequest('/photos/capture', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function getPhotoImageUrl(photoId, download = false) {
  return `${BASE}/photos/${encodeURIComponent(photoId)}/image${download ? '?download=1' : ''}`;
}

export function deletePhoto(photoId) {
  return apiRequest(`/photos/${encodeURIComponent(photoId)}`, {
    method: 'DELETE',
  });
}

/**
 * Play a short alert tone via Web Audio API when optional sound alerts are enabled.
 */
export function playAlertBeep() {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(880, ctx.currentTime);
    osc.frequency.setValueAtTime(660, ctx.currentTime + 0.14);
    gain.gain.setValueAtTime(0.14, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.34);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.35);
    setTimeout(() => ctx.close().catch(() => {}), 500);
  } catch {
    // Ignore autoplay blocks gracefully
  }
}

export function formatDateTime(isoString) {
  if (!isoString) return '—';
  const d = new Date(isoString);
  if (Number.isNaN(d.getTime())) return isoString;
  return d.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}
