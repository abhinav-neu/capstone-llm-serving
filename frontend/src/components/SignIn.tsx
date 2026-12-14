import { FormEvent, useState } from "react";
import {
  authMessage,
  confirmSignUp,
  forgotPassword,
  NeedsConfirmation,
  resendCode,
  resetPassword,
  signIn,
  signUp,
} from "../auth";

type Mode = "signin" | "signup" | "confirm" | "forgot" | "reset";

const HEADINGS: Record<Mode, { title: string; lead: string }> = {
  signin: { title: "Welcome back", lead: "Sign in to pick up where you left off." },
  signup: { title: "Create your account", lead: "Chats are saved to your account." },
  confirm: { title: "Check your email", lead: "Enter the 6-digit code we sent to" },
  forgot: { title: "Reset your password", lead: "We'll email you a code to set a new one." },
  reset: { title: "Set a new password", lead: "Enter the code we sent to" },
};

/** The in-app sign-in screen. Calls onSignedIn once Cognito has a session. */
export default function SignIn({ onSignedIn }: { onSignedIn: () => void }) {
  const [mode, setMode] = useState<Mode>("signin");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [code, setCode] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const go = (next: Mode, message: string | null = null) => {
    setMode(next);
    setError(null);
    setNotice(message);
    setCode("");
    if (next !== "confirm") setPassword((p) => (next === "signin" ? p : ""));
  };

  const run = async (work: () => Promise<void>) => {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      await work();
    } catch (e) {
      if (e instanceof NeedsConfirmation) {
        await resendCode(email).catch(() => undefined);
        go("confirm", "Your email isn't verified yet. We sent you a new code.");
      } else {
        setError(authMessage(e));
      }
    } finally {
      setBusy(false);
    }
  };

  /** Checks the fields before Cognito sees them; returns a message or null. */
  const problem = (): string | null => {
    const needsEmail = mode === "signin" || mode === "signup" || mode === "forgot";
    if (needsEmail && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim())) return "Enter a valid email address.";
    if ((mode === "confirm" || mode === "reset") && !/^\d{6}$/.test(code.trim()))
      return "Enter the 6-digit code from the email.";
    if (mode === "signin" && !password) return "Enter your password.";
    if ((mode === "signup" || mode === "reset") && !(password.length >= 8 && /[a-z]/.test(password) && /\d/.test(password)))
      return "Use at least 8 characters with a lowercase letter and a number.";
    return null;
  };

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (busy) return;
    const invalid = problem();
    if (invalid) {
      setNotice(null);
      setError(invalid);
      return;
    }
    switch (mode) {
      case "signin":
        return run(async () => {
          await signIn(email, password);
          onSignedIn();
        });
      case "signup":
        return run(async () => {
          await signUp(email, password);
          go("confirm");
        });
      case "confirm":
        return run(async () => {
          await confirmSignUp(email, code);
          if (password) {
            await signIn(email, password);
            onSignedIn();
          } else {
            go("signin", "Email verified. Sign in to continue.");
          }
        });
      case "forgot":
        return run(async () => {
          await forgotPassword(email);
          go("reset");
        });
      case "reset":
        return run(async () => {
          await resetPassword(email, code, password);
          go("signin", "Password updated. Sign in with your new password.");
        });
    }
  };

  const heading = HEADINGS[mode];
  const needsEmail = mode === "signin" || mode === "signup" || mode === "forgot";
  const needsCode = mode === "confirm" || mode === "reset";
  const needsPassword = mode === "signin" || mode === "signup" || mode === "reset";
  const button = {
    signin: "Sign in",
    signup: "Create account",
    confirm: "Verify email",
    forgot: "Send code",
    reset: "Update password",
  }[mode];

  return (
    <div className="auth-page">
      <div className="auth-brand">
        <span className="auth-mark">✳</span> Capstone
      </div>
      <form className="auth-card" onSubmit={submit} noValidate>
        <h1>{heading.title}</h1>
        <p className="auth-lead">
          {heading.lead}
          {needsCode && <strong> {email}</strong>}
          {needsCode && "."}
        </p>

        {notice && <div className="auth-notice">{notice}</div>}
        {error && (
          <div className="auth-error" role="alert">
            {error}
          </div>
        )}

        {needsEmail && (
          <label>
            Email
            <input
              type="email"
              autoComplete="email"
              autoFocus
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
            />
          </label>
        )}
        {needsCode && (
          <label>
            Verification code
            <input
              inputMode="numeric"
              autoComplete="one-time-code"
              autoFocus
              required
              value={code}
              onChange={(e) => setCode(e.target.value)}
            />
          </label>
        )}
        {needsPassword && (
          <label>
            <span className="auth-label-row">
              {mode === "reset" ? "New password" : "Password"}
              {mode === "signin" && (
                <button type="button" className="auth-link" onClick={() => go("forgot")}>
                  Forgot password?
                </button>
              )}
            </span>
            <input
              type="password"
              autoComplete={mode === "signin" ? "current-password" : "new-password"}
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
            />
            {mode !== "signin" && <span className="auth-hint">At least 8 characters, with a lowercase letter and a number.</span>}
          </label>
        )}

        <button className="primary auth-submit" disabled={busy}>
          {busy ? "One moment…" : button}
        </button>

        <div className="auth-switch">
          {mode === "signin" && (
            <>
              New here?{" "}
              <button type="button" className="auth-link" onClick={() => go("signup")}>
                Create an account
              </button>
            </>
          )}
          {mode === "signup" && (
            <>
              Already have an account?{" "}
              <button type="button" className="auth-link" onClick={() => go("signin")}>
                Sign in
              </button>
            </>
          )}
          {mode === "confirm" && (
            <>
              No code?{" "}
              <button
                type="button"
                className="auth-link"
                disabled={busy}
                onClick={() => run(async () => {
                  await resendCode(email);
                  setNotice("We sent a new code.");
                })}
              >
                Send it again
              </button>
            </>
          )}
          {(mode === "forgot" || mode === "reset") && (
            <button type="button" className="auth-link" onClick={() => go("signin")}>
              Back to sign in
            </button>
          )}
        </div>
      </form>
      <p className="auth-foot">Qwen3.5-2B, served on AWS.</p>
    </div>
  );
}
