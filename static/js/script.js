// Smooth scroll to top
document.addEventListener("DOMContentLoaded", () => {
  const toTop = document.createElement("button");
  toTop.innerText = "⬆️";
  toTop.className = "btn btn-secondary position-fixed bottom-0 end-0 m-3";
  toTop.onclick = () => window.scrollTo({ top: 0, behavior: 'smooth' });
  document.body.appendChild(toTop);
});
