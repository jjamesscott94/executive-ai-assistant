import React from "react";
import { createRoot } from "react-dom/client";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeRaw from "rehype-raw";

function passthrough(tag, className) {
  return function Passthrough({ node: _node, children, className: childClass, ...props }) {
    return React.createElement(
      tag,
      { ...props, className: [className, childClass].filter(Boolean).join(" ") },
      children,
    );
  };
}

// Same plugin list and element map as Agent Inbox MarkdownText
// (src/components/ui/markdown-text.tsx at f1616f3e7998e7e4fd574545b9558554d88d9c49).
// iframe and img are not overridden, so they take react-markdown's default path.
const components = {
  pre: passthrough("pre", "my-1 rounded-lg bg-muted p-4 text-wrap break-words whitespace-pre-wrap"),
  code: ({ node: _node, className, ...props }) =>
    React.createElement("code", {
      ...props,
      className: className
        ? `block font-mono text-sm ${className}`
        : "rounded bg-muted px-1.5 py-0.5 font-mono text-sm",
    }),
  details: passthrough("details", "my-2 rounded-lg border p-4"),
  summary: passthrough("summary", "cursor-pointer font-medium"),
  h1: passthrough("h1", "scroll-m-20 text-4xl font-extrabold tracking-tight lg:text-5xl mb-2"),
  h2: passthrough("h2", "scroll-m-20 text-3xl font-semibold tracking-tight"),
  h3: passthrough("h3", "scroll-m-20 text-2xl font-semibold tracking-tight"),
  h4: passthrough("h4", "scroll-m-20 text-xl font-semibold tracking-tight"),
  h5: passthrough("h5", "scroll-m-20 text-lg font-semibold tracking-tight"),
  h6: passthrough("h6", "scroll-m-20 text-base font-semibold tracking-tight"),
  ul: passthrough("ul", "ml-6 list-disc [&>li]:mt-1"),
  ol: passthrough("ol", "ml-6 list-decimal [&>li]:mt-1"),
  li: passthrough("li", "ml-4"),
  a: ({ node: _node, className, ...props }) =>
    React.createElement("a", {
      target: "_blank",
      rel: "noopener noreferrer",
      className: ["font-medium underline underline-offset-4 break-all", className]
        .filter(Boolean)
        .join(" "),
      ...props,
    }),
};

const root = createRoot(document.getElementById("root"));
root.render(
  React.createElement(
    "div",
    { className: "pt-6 pb-2" },
    React.createElement(Markdown, {
      className: "text-wrap break-words whitespace-pre-wrap",
      remarkPlugins: [remarkGfm],
      rehypePlugins: [rehypeRaw],
      components,
      children: window.__markdown,
    }),
  ),
);

window.__report = () => ({
  executed: Boolean(window.__xss || window.__stolen),
  text: document.body ? document.body.innerText : "",
});
