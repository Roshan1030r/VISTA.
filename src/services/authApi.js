const API_BASE = '/api/auth';

export const SECURITY_QUESTIONS = [
  'What is your childhood nickname?',
  'What was the name of your first school?',
  'What is your favourite memorable place?',
  "What was your first pet's name?",
];

export const GMAIL_REGEX = /^[a-zA-Z0-9](?:[a-zA-Z0-9._%+-]{0,62}[a-zA-Z0-9])?@gmail\.com$/i;

export function isValidGmail(email) {
  const cleaned = email.trim().toLowerCase();
  if (!cleaned || cleaned.includes('..')) return false;
  return GMAIL_REGEX.test(cleaned);
}

async function parseResponse(response) {
  let data = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok) {
    let message = 'An unexpected authentication error occurred.';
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

export async function fetchCurrentUser() {
  const response = await fetch(`${API_BASE}/me`, {
    method: 'GET',
    credentials: 'include',
  });
  if (response.status === 401) {
    return null;
  }
  const data = await parseResponse(response);
  return data?.user || null;
}

export async function loginUser({ email, password, rememberMe }) {
  const response = await fetch(`${API_BASE}/login`, {
    method: 'POST',
    credentials: 'include',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      email: email.trim().toLowerCase(),
      password,
      remember_me: Boolean(rememberMe),
    }),
  });
  const data = await parseResponse(response);
  return data.user;
}

export async function signupUser({
  fullName,
  email,
  password,
  confirmPassword,
  securityQuestion,
  securityAnswer,
}) {
  const response = await fetch(`${API_BASE}/signup`, {
    method: 'POST',
    credentials: 'include',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      full_name: fullName.trim(),
      email: email.trim().toLowerCase(),
      password,
      confirm_password: confirmPassword,
      security_question: securityQuestion,
      security_answer: securityAnswer.trim(),
    }),
  });
  const data = await parseResponse(response);
  return {
    user: data.user,
    confirmationRequired: Boolean(data.confirmation_required),
    message: data.message || 'Account created successfully.',
  };
}

export async function resendConfirmationEmail(email) {
  const response = await fetch(`${API_BASE}/resend`, {
    method: 'POST',
    credentials: 'include',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      email: email.trim().toLowerCase(),
    }),
  });
  return parseResponse(response);
}

export async function logoutUser() {
  const response = await fetch(`${API_BASE}/logout`, {
    method: 'POST',
    credentials: 'include',
  });
  return parseResponse(response);
}
