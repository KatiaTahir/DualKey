import { render } from "preact";
import "./styles.css";
import { App } from "./app";
import { startBackground } from "./lib/bg";

render(<App />, document.getElementById("app")!);
// the background canvas starts after first paint so it never delays the landing page
// (after load + a short delay, in an idle slot, so it never competes with first render)
const idle = (window as any).requestIdleCallback ?? ((f: () => void) => setTimeout(f, 200));
const kick = () => setTimeout(() => idle(() => startBackground()), 1200);
document.readyState === "complete" ? kick() : addEventListener("load", kick, { once: true });
