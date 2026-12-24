# JavaScript, React & TypeScript Quick Facts
- Use strict TypeScript types; avoid `any` unless unavoidable and documented.
- Keep components small and pure; derive state instead of duplicating it in `useEffect`.
- Clean up event listeners, timers, and `AbortController` requests inside `useEffect` return callbacks.
- Prefer semantic HTML and accessible labels (`aria-label`, proper `<button>` vs `<div>`).
