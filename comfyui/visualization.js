// Upstream Stable Fast 3D viewer, adapted for this custom-node folder name and local node IDs.
import { app } from "/scripts/app.js";

class Visualizer {
    constructor(node, container) {
        this.node = node;
        this.container = container;
        this.pendingGlb = null;
        this.iframe = document.createElement("iframe");
        this.iframe.title = "Stable Fast 3D model preview";
        this.iframe.loading = "lazy";
        this.iframe.scrolling = "no";
        this.iframe.addEventListener("load", () => this._applyPending());
        this.iframe.src = new URL("./web/visualizer.html", import.meta.url).href;
        container.appendChild(this.iframe);
    }
    _applyPending() {
        if (!this.pendingGlb || !this.iframe.contentWindow) return;
        const script = this.iframe.contentWindow.document.getElementById("visualizer");
        if (!script) return;
        script.setAttribute("b64_glb", this.pendingGlb);
        script.setAttribute("timestamp", Date.now().toString());
    }
    update(glb) { this.pendingGlb = glb; this._applyPending(); }
    remove() { this.container?.remove(); }
}

function createWidget(node, hostApp) {
    const container = document.createElement("div");
    const visualizer = new Visualizer(node, container);
    const widget = {
        type: "StableFast3DViewer", name: "preview", callback: () => {},
        visualizer: container, parent: node,
        draw(ctx, drawnNode, widgetWidth, widgetY, widgetHeight) {
            const margin = 10, topOffset = 5;
            const visible = hostApp.canvas.ds.scale > 0.5;
            const width = widgetWidth - margin * 4;
            const bounds = ctx.canvas.getBoundingClientRect();
            const transform = new DOMMatrix()
                .scaleSelf(bounds.width / ctx.canvas.width, bounds.height / ctx.canvas.height)
                .multiplySelf(ctx.getTransform())
                .translateSelf(margin, margin + widgetY);
            Object.assign(container.style, {
                left: `${transform.a * margin + transform.e}px`,
                top: `${transform.d + transform.f + topOffset}px`,
                width: `${width * transform.a}px`,
                height: `${Math.max(120, width * transform.d - widgetHeight - margin * 15 * transform.d)}px`,
                position: "absolute", overflow: "hidden",
                zIndex: hostApp.graph._nodes.indexOf(drawnNode),
            });
            Object.assign(visualizer.iframe.style, {width:"100%",height:"100%",border:"0"});
            container.hidden = !visible;
        },
    };
    document.body.appendChild(container);
    node.addCustomWidget(widget);
    node.onDrawBackground = () => { visualizer.iframe.hidden = Boolean(node.flags?.collapsed); };
    node.onRemoved = () => visualizer.remove();
    node.onResize = function () {
        let [width,height] = this.size;
        if (width <= 600) width = 600;
        if (height <= 500) height = 500;
        if (width > 600) height = width - 100;
        this.size = [width,height];
    };
    node.updateParameters = (glb) => visualizer.update(glb);
}
function registerVisualizer(nodeType,nodeData) {
    const supported = new Set(["StableFast3DSave","StableFast3DPreview","StableFast3DLocalSaveGLB"]);
    if (!supported.has(nodeData.name)) return;
    const original = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = async function () {
        const result = original?.apply(this,arguments);
        createWidget(this,app);
        this.setSize([512,512]);
        return result;
    };
    nodeType.prototype.onExecuted = function(message) {
        const glb = message?.glbs?.[0];
        if (glb) this.updateParameters(glb);
    };
}
app.registerExtension({
    name:"StableFast3D.Visualizer",
    async beforeRegisterNodeDef(nodeType,nodeData) { registerVisualizer(nodeType,nodeData); },
});
