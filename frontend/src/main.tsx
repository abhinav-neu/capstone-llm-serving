import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import App from "./App";
import { loadConfig } from "./config";
import { initAuth } from "./auth";
import "./styles.css";

loadConfig().then((config) => {
  initAuth(config);
  ReactDOM.createRoot(document.getElementById("root")!).render(
    <React.StrictMode>
      <BrowserRouter>
        <App config={config} />
      </BrowserRouter>
    </React.StrictMode>,
  );
});
