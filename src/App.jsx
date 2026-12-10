import React, { useState, useEffect, useCallback } from 'react';
import { Loader2 } from 'lucide-react';
import LandingPage from './pages/LandingPage';
import AuthPage from './pages/AuthPage';
import DashboardPage from './pages/DashboardPage';
import { fetchCurrentUser, logoutUser } from './services/authApi';

const BASE_PREFIX = (import.meta.env.BASE_URL || '/').replace(/\/+$/, '');

function normalizePath(pathname) {
  let raw = pathname || '/';
  if (BASE_PREFIX && raw.toLowerCase().startsWith(BASE_PREFIX.toLowerCase())) {
    raw = raw.slice(BASE_PREFIX.length) || '/';
  }
  const clean = raw.replace(/\/+$/, '') || '/';
  return clean.toLowerCase();
}

function withBasePath(routePath) {
  const clean = routePath === '/' ? '/' : `/${routePath.replace(/^\/+/, '')}`;
  if (!BASE_PREFIX) return clean;
  return clean === '/' ? `${BASE_PREFIX}/` : `${BASE_PREFIX}${clean}`;
}

export default function App() {
  const [path, setPath] = useState(() => normalizePath(window.location.pathname));
  const [user, setUser] = useState(null);
  const [authChecked, setAuthChecked] = useState(false);

  const navigate = useCallback((nextPath, { replace = false } = {}) => {
    const targetRoute = normalizePath(nextPath);
    const browserUrl = withBasePath(targetRoute);
    if (replace) {
      window.history.replaceState({}, '', browserUrl);
    } else if (normalizePath(window.location.pathname) !== targetRoute) {
      window.history.pushState({}, '', browserUrl);
    }
    setPath(targetRoute);
    window.scrollTo({ top: 0, behavior: 'auto' });
  }, []);

  // Verify existing local session on load so auth survives restarts and page refreshes
  useEffect(() => {
    let mounted = true;
    fetchCurrentUser()
      .then((currentUser) => {
        if (mounted) {
          setUser(currentUser);
          setAuthChecked(true);
        }
      })
      .catch(() => {
        if (mounted) {
          setUser(null);
          setAuthChecked(true);
        }
      });

    return () => {
      mounted = false;
    };
  }, []);

  // Keep browser Back / Forward navigation synchronized
  useEffect(() => {
    const onPopState = () => {
      setPath(normalizePath(window.location.pathname));
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  // Enforce route protection after session check completes
  useEffect(() => {
    if (!authChecked) return;

    if (path === '/dashboard' && !user) {
      navigate('/auth', { replace: true });
    } else if ((path === '/auth' || path === '/login' || path === '/signup') && user) {
      navigate('/dashboard', { replace: true });
    }
  }, [authChecked, path, user, navigate]);

  const handleLaunchPlatform = () => {
    if (user) {
      navigate('/dashboard');
    } else {
      navigate('/auth');
    }
  };

  const handleAuthSuccess = (authenticatedUser) => {
    setUser(authenticatedUser);
    navigate('/dashboard', { replace: true });
  };

  const handleLogout = async () => {
    try {
      await logoutUser();
    } catch {
      // Clear local session state and redirect home even if cookie is already expired
    } finally {
      setUser(null);
      navigate('/', { replace: true });
    }
  };

  const isAuthRoute = path === '/auth' || path === '/login' || path === '/signup';
  const isDashboardRoute = path === '/dashboard';

  if (!authChecked && (isDashboardRoute || isAuthRoute)) {
    return (
      <div
        style={{
          minHeight: '100vh',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          backgroundColor: 'var(--bg-primary)',
          color: '#60a5fa',
        }}
      >
        <Loader2 size={28} className="spin" />
      </div>
    );
  }

  if (isDashboardRoute) {
    if (!user) return null;
    return <DashboardPage user={user} onLogout={handleLogout} />;
  }

  if (isAuthRoute) {
    return (
      <AuthPage
        initialTab={path === '/signup' ? 'signup' : 'login'}
        onAuthSuccess={handleAuthSuccess}
        onBackHome={() => navigate('/')}
      />
    );
  }

  return <LandingPage onLaunchPlatform={handleLaunchPlatform} />;
}
