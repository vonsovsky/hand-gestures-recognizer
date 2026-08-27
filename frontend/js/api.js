// Thin wrapper over the FastAPI endpoints.

async function request(method, url, body) {
  const response = await fetch(url, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });

  if (!response.ok) {
    let detail = response.statusText;

    try {
      const payload = await response.json();
      detail = typeof payload.detail === "string" ? payload.detail : detail;
    } catch (error) {
      /* keep statusText */
    }

    throw new Error(detail);
  }

  return response.status === 204 ? null : response.json();
}

export const api = {
  listPredefined: () => request("GET", "/api/predefined-gestures"),

  listCustom: () => request("GET", "/api/custom-gestures"),
  createCustom: (data) => request("POST", "/api/custom-gestures", data),
  updateCustom: (id, data) => request("PATCH", `/api/custom-gestures/${id}`, data),
  deleteCustom: (id) => request("DELETE", `/api/custom-gestures/${id}`),

  listSamples: (id) => request("GET", `/api/custom-gestures/${id}/samples`),
  saveSamples: (id, samples) =>
    request("PUT", `/api/custom-gestures/${id}/samples`, { samples }),
  clearSamples: (id) => request("DELETE", `/api/custom-gestures/${id}/samples`),
};

export function toast(message, isError = false) {
  const element = document.createElement("div");

  element.className = isError ? "toast error" : "toast";
  element.textContent = message;

  document.body.appendChild(element);

  setTimeout(() => element.remove(), 3200);
}
