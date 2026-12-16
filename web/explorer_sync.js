import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const workflowRoute = "/poi/explorer/workflow";
const workflowEvent = "poi.explorer.workflow_updated";

function canonicalJson(value) {
    return JSON.stringify(value, (_, item) => {
        if (item && typeof item === "object" && !Array.isArray(item)) {
            return Object.fromEntries(Object.entries(item).sort(([a], [b]) => a.localeCompare(b)));
        }
        return item;
    });
}

function isNewer(remote, local) {
    return remote.workflow_id !== local.workflow_id || remote.revision > local.revision;
}

class WorkflowRequestError extends Error {
    constructor(method, status) {
        super(`Explorer workflow ${method} failed (${status})`);
        this.retryable = status < 400 || status >= 500 || [408, 425, 429].includes(status);
    }
}

function conflictBadge(reload, forcePush) {
    const badge = document.createElement("aside");
    badge.setAttribute("role", "status");
    Object.assign(badge.style, {
        position: "fixed",
        inset: "auto 1rem 1rem auto",
        zIndex: "10000",
        display: "none",
        alignItems: "center",
        gap: "0.5rem",
        padding: "0.6rem 0.8rem",
        borderRadius: "0.5rem",
        background: "var(--comfy-menu-bg, #222)",
        color: "var(--input-text, #eee)",
        border: "1px solid var(--border-color, #555)",
        font: "inherit",
    });
    const message = document.createElement("span");
    const reloadButton = document.createElement("button");
    const forceButton = document.createElement("button");
    for (const button of [reloadButton, forceButton]) {
        button.type = "button";
        Object.assign(button.style, {
            padding: "0.25rem 0.55rem",
            border: "1px solid var(--border-color, #555)",
            borderRadius: "0.3rem",
            background: "var(--comfy-input-bg, #343434)",
            color: "inherit",
            font: "inherit",
        });
    }
    reloadButton.textContent = "Reload";
    forceButton.textContent = "Force Push";
    reloadButton.addEventListener("click", reload);
    forceButton.addEventListener("click", forcePush);
    badge.append(message, reloadButton, forceButton);
    document.body.append(badge);

    return {
        show(remote, error) {
            message.textContent = error || "Explorer workflow changed";
            reloadButton.disabled = !remote.ui_metadata?.workflow;
            if (reloadButton.disabled) {
                reloadButton.title = "The saved prompt has no editable ComfyUI workflow";
            } else {
                reloadButton.removeAttribute("title");
            }
            badge.style.display = "flex";
        },
        hide() {
            badge.style.display = "none";
        },
    };
}

function startSync() {
    let head;
    let conflict;
    let lastSaved;
    let dirty = false;
    let checkingRemote = false;
    let running = false;
    let reloading = false;
    let action;
    let timer;
    let badge;

    async function fetchHead() {
        const response = await api.fetchApi(workflowRoute, { cache: "no-store", skipStatusRetry: true });
        if (!response.ok) throw new WorkflowRequestError("GET", response.status);
        return await response.json();
    }

    function showConflict(remote, error) {
        conflict = remote;
        badge ??= conflictBadge(() => choose("reload"), () => choose("force"));
        badge.show(remote, error);
    }

    function clearConflict() {
        conflict = undefined;
        badge?.hide();
    }

    async function push(force) {
        dirty = false;
        const { output, workflow } = await app.graphToPrompt();
        const snapshot = { api_prompt: output, ui_metadata: { workflow } };
        const signature = canonicalJson(snapshot);
        if (!force && signature === lastSaved) return;

        if (!force && lastSaved === undefined && head.revision > 0) {
            if (canonicalJson(head.api_prompt) !== canonicalJson(output)) {
                showConflict(head);
                return;
            }
            if (signature === canonicalJson({
                api_prompt: head.api_prompt,
                ui_metadata: head.ui_metadata,
            })) {
                lastSaved = signature;
                return;
            }
        }

        // The debounce and single writer cover graph export as well as the HTTP request.
        const response = await api.fetchApi(workflowRoute, {
            method: "POST",
            skipStatusRetry: true,
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                ...(head.workflow_id ? { workflow_id: head.workflow_id } : {}),
                base_revision: head.revision,
                ...(force ? { force: true } : {}),
                ...snapshot,
            }),
        });
        if (response.status === 409) {
            const { current_revision, ...remote } = await response.json();
            showConflict({ ...remote, revision: current_revision });
            return;
        }
        if (!response.ok) throw new WorkflowRequestError("POST", response.status);
        head = await response.json();
        lastSaved = signature;
        clearConflict();
    }

    async function reload() {
        const remote = await fetchHead();
        if (!remote.ui_metadata?.workflow) {
            showConflict(remote, "Explorer workflow has no editable graph");
            return;
        }
        reloading = true;
        try {
            const loaded = await app.loadGraphData(remote.ui_metadata.workflow);
            if (loaded === false) throw new Error("ComfyUI could not load the saved workflow");
            const { output, workflow } = await app.graphToPrompt();
            lastSaved = canonicalJson({ api_prompt: output, ui_metadata: { workflow } });
            head = remote;
            dirty = false;
            clearConflict();
        } finally {
            reloading = false;
        }
    }

    async function drain() {
        if (running) return;
        running = true;
        let retry = false;
        try {
            head ??= await fetchHead();
            while (action || checkingRemote || (dirty && !conflict)) {
                const selected = action;
                action = undefined;
                if (selected === "reload") {
                    await reload();
                } else if (selected === "force") {
                    await push(true);
                } else if (checkingRemote) {
                    checkingRemote = false;
                    const remote = await fetchHead();
                    if (isNewer(remote, head)) {
                        showConflict(remote);
                    } else if (remote.revision === head.revision) {
                        head.boot_id = remote.boot_id;
                    }
                } else {
                    await push(false);
                }
            }
        } catch (error) {
            console.warn("[poi.explorer.sync]", error);
            dirty = true;
            checkingRemote = true;
            if (conflict) {
                showConflict(conflict, "Explorer sync failed. Try again.");
            } else {
                retry = !(error instanceof WorkflowRequestError) || error.retryable;
            }
        } finally {
            running = false;
            if (action || retry) schedule(retry ? 2000 : 0);
        }
    }

    function schedule(delay = 150) {
        clearTimeout(timer);
        timer = setTimeout(drain, delay);
    }

    function graphChanged() {
        if (reloading) return;
        dirty = true;
        schedule();
    }

    function choose(selected) {
        action = selected;
        schedule(0);
    }

    api.addEventListener("graphChanged", graphChanged);
    api.addEventListener(workflowEvent, ({ detail }) => {
        if (head && !isNewer(detail, head)) return;
        // The socket event can also come from another ComfyUI user. Read this user's head.
        checkingRemote = true;
        schedule(0);
    });
    api.addEventListener("reconnected", () => {
        checkingRemote = true;
        schedule(0);
    });
    return graphChanged;
}

let graphChanged;
app.registerExtension({
    name: "poi.explorer.sync",
    setup() {
        graphChanged = startSync();
    },
    afterLoadGraph() {
        graphChanged?.();
    },
});
