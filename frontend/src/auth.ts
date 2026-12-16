// In-app Cognito sign-in (amazon-cognito-identity-js, SRP flow: the password never leaves the
// browser, only an SRP proof does). Tokens live in sessionStorage: gone when the tab closes,
// kept across a reload. The library refreshes the access token with the refresh token.
import {
  AuthenticationDetails,
  CognitoUser,
  CognitoUserAttribute,
  CognitoUserPool,
  CognitoUserSession,
  ISignUpResult,
} from "amazon-cognito-identity-js";
import type { AppConfig } from "./config";

export interface Session {
  email: string;
  getAccessToken(): Promise<string | null>;
  signOut(): Promise<void>;
}

let pool: CognitoUserPool | null = null;

export function initAuth(cfg: AppConfig) {
  if (cfg.authMode !== "cognito") return;
  // authority is https://cognito-idp.<region>.amazonaws.com/<userPoolId>
  const userPoolId = cfg.authority!.split("/").pop()!;
  pool = new CognitoUserPool({ UserPoolId: userPoolId, ClientId: cfg.clientId!, Storage: window.sessionStorage });
}

export const authEnabled = () => pool !== null;

function userFor(email: string): CognitoUser {
  return new CognitoUser({ Username: email.trim().toLowerCase(), Pool: pool!, Storage: window.sessionStorage });
}

/** Turns a Cognito error into a sentence for the form. */
export function authMessage(err: unknown): string {
  const e = err as { code?: string; name?: string; message?: string };
  switch (e?.code ?? e?.name) {
    case "NotAuthorizedException":
      return "Incorrect email or password.";
    case "UserNotFoundException":
      return "Incorrect email or password.";
    case "UsernameExistsException":
      return "An account with this email already exists. Sign in instead.";
    case "CodeMismatchException":
      return "That code is not right. Check the email and try again.";
    case "ExpiredCodeException":
      return "That code has expired. Send a new one.";
    case "InvalidPasswordException":
      return "Use at least 8 characters with a lowercase letter and a number.";
    case "LimitExceededException":
    case "TooManyRequestsException":
      return "Too many attempts. Wait a few minutes and try again.";
    case "InvalidParameterException":
      return e.message ?? "Check the details and try again.";
    default:
      return e?.message ?? "Something went wrong. Try again.";
  }
}

/** Thrown by signIn when the account exists but its email is not verified yet. */
export class NeedsConfirmation extends Error {}

export function signIn(email: string, password: string): Promise<void> {
  const user = userFor(email);
  const details = new AuthenticationDetails({ Username: email.trim().toLowerCase(), Password: password });
  return new Promise((resolve, reject) => {
    user.authenticateUser(details, {
      onSuccess: () => resolve(),
      onFailure: (err) =>
        reject(err?.code === "UserNotConfirmedException" ? new NeedsConfirmation(err.message) : err),
      newPasswordRequired: () =>
        reject(new Error("This account needs a new password. Use “Forgot password?” to set one.")),
    });
  });
}

export function signUp(email: string, password: string): Promise<ISignUpResult> {
  const address = email.trim().toLowerCase();
  const attrs = [new CognitoUserAttribute({ Name: "email", Value: address })];
  return new Promise((resolve, reject) =>
    pool!.signUp(address, password, attrs, [], (err, result) => (err ? reject(err) : resolve(result!))),
  );
}

export function confirmSignUp(email: string, code: string): Promise<void> {
  return new Promise((resolve, reject) =>
    userFor(email).confirmRegistration(code.trim(), true, (err) => (err ? reject(err) : resolve())),
  );
}

export function resendCode(email: string): Promise<void> {
  return new Promise((resolve, reject) =>
    userFor(email).resendConfirmationCode((err) => (err ? reject(err) : resolve())),
  );
}

export function forgotPassword(email: string): Promise<void> {
  return new Promise((resolve, reject) =>
    userFor(email).forgotPassword({ onSuccess: () => resolve(), onFailure: reject, inputVerificationCode: () => resolve() }),
  );
}

export function resetPassword(email: string, code: string, password: string): Promise<void> {
  return new Promise((resolve, reject) =>
    userFor(email).confirmPassword(code.trim(), password, { onSuccess: () => resolve(), onFailure: reject }),
  );
}

/** The signed-in user's session, refreshed if the access token has expired. */
function validSession(user: CognitoUser): Promise<CognitoUserSession | null> {
  return new Promise((resolve) =>
    user.getSession((err: Error | null, session: CognitoUserSession | null) =>
      resolve(!err && session?.isValid() ? session : null),
    ),
  );
}

const LOCAL_SESSION: Session = {
  email: "local developer",
  async getAccessToken() {
    return null;
  },
  async signOut() {
    window.location.assign("/");
  },
};

/** The current session, or null when the user must sign in. */
export async function currentSession(): Promise<Session | null> {
  if (!pool) return LOCAL_SESSION;
  const user = pool.getCurrentUser();
  if (!user) return null;
  const first = await validSession(user);
  if (!first) return null;
  return {
    email: (first.getIdToken().payload.email as string) ?? user.getUsername(),
    async getAccessToken() {
      const s = await validSession(user);
      return s ? s.getAccessToken().getJwtToken() : null;
    },
    async signOut() {
      user.signOut();
      window.location.assign("/");
    },
  };
}
