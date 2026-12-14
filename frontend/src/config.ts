// Deploy-time settings. CDK writes /config.json next to the built app (BucketDeployment),
// so one build works in every deployment. Without it (vite dev server), auth is off and the
// gateway must run with AUTH_MODE=off.
export interface AppConfig {
  authMode: "cognito" | "none";
  apiBase: string;
  authority?: string;
  clientId?: string;
}

const LOCAL: AppConfig = { authMode: "none", apiBase: "/api" };

export async function loadConfig(): Promise<AppConfig> {
  try {
    const resp = await fetch("/config.json", { cache: "no-store" });
    if (!resp.ok) return LOCAL;
    const data = await resp.json();
    return { ...LOCAL, ...data };
  } catch {
    // The dev server answers /config.json with index.html, which is not JSON.
    return LOCAL;
  }
}
