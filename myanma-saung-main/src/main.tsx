import { createRoot } from "react-dom/client";
import App from "./App.tsx";
import "./index.css";
// The static showcase and the React build use the same glass and gesture code.
import "../../saung-showcase/public/liquid/glass.css";
import "../../saung-showcase/public/liquid/optics.js";
import "../../saung-showcase/public/liquid/motion.js";
import "../../saung-showcase/public/liquid/slides.js";

createRoot(document.getElementById("root")!).render(<App />);
