const WORLD_SIZE = 1024;

// Agent struct: gene(10) + body(12) + organs(12*8) floats = 118 floats = 472 bytes
// struct Agent { gene: array<f32,10>, body: array<f32,12>, organs: array<f32,96> }
const AGENT_SIZE_BYTES = 472;

function assertWebGPU() {
  if (!('gpu' in navigator)) {
    throw new Error('WebGPU not supported. Use a recent Chrome/Edge with WebGPU enabled.');
  }
}

function makeHud() {
  const el = document.createElement('pre');
  el.style.position = 'fixed';
  el.style.left = '12px';
  el.style.top = '12px';
  el.style.margin = '0';
  el.style.padding = '10px 12px';
  el.style.background = 'rgba(0,0,0,0.55)';
  el.style.color = '#e6edf3';
  el.style.font = '12px/1.4 ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace';
  el.style.whiteSpace = 'pre-wrap';
  el.style.maxWidth = 'min(720px, calc(100vw - 24px))';
  el.textContent = 'Starting…';
  document.body.appendChild(el);
  return el;
}

async function withErrorScope(device, label, fn) {
  // Collect validation/internal/OOM errors that would otherwise only show in console.
  device.pushErrorScope('validation');
  device.pushErrorScope('internal');
  device.pushErrorScope('out-of-memory');

  let result;
  let thrown;
  try {
    result = fn();
  } catch (e) {
    thrown = e;
  }

  const oom = await device.popErrorScope();
  const internal = await device.popErrorScope();
  const validation = await device.popErrorScope();

  const messages = [];
  if (validation) messages.push(`[${label}] validation: ${validation.message}`);
  if (internal) messages.push(`[${label}] internal: ${internal.message}`);
  if (oom) messages.push(`[${label}] oom: ${oom.message}`);

  return { result, thrown, messages };
}

async function init() {
  assertWebGPU();

  const hud = makeHud();
  const setHud = (s) => {
    hud.textContent = s;
  };

  if (location.protocol === 'file:') {
    throw new Error('This page must be served over http(s). Open http://localhost:8000 instead of file://');
  }

  const canvas = document.getElementById('c');
  const canvasRectToPixel = (ev) => {
    const rect = canvas.getBoundingClientRect();
    const sx = canvas.width / rect.width;
    const sy = canvas.height / rect.height;
    const x = (ev.clientX - rect.left) * sx;
    const y = (ev.clientY - rect.top) * sy;
    return { x, y };
  };

  // Camera: center in world pixels + zoom (screen/world scale).
  const camera = {
    zoom: 1.0,
    centerX: WORLD_SIZE * 0.5,
    centerY: WORLD_SIZE * 0.5,
  };
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No GPU adapter available.');

  const device = await adapter.requestDevice();

  device.addEventListener('uncapturederror', (ev) => {
    const msg = ev?.error?.message ?? String(ev?.error ?? ev);
    setHud(`WebGPU uncaptured error:\n${msg}`);
  });

  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();

  context.configure({
    device,
    format,
    alphaMode: 'opaque',
  });

  setHud(`WebGPU ready\ncanvas: ${canvas.width}x${canvas.height}\nformat: ${format}`);

  const sharedShaderCode = await (await fetch('./src/shared.wgsl')).text();
  const agentShaderCode = await (await fetch('./src/agent.wgsl')).text();
  const computeShaderCode = await (await fetch('./src/compute.wgsl')).text();
  const physicsShaderCode = await (await fetch('./src/physics.wgsl')).text();
  const renderShaderCode = await (await fetch('./src/render.wgsl')).text();

  // WGSL has no native include; we concatenate: shared -> agent -> specific
  const computeModule = device.createShaderModule({ code: `${sharedShaderCode}\n${agentShaderCode}\n${computeShaderCode}` });
  const physicsModule = device.createShaderModule({ code: `${sharedShaderCode}\n${agentShaderCode}\n${physicsShaderCode}` });
  const renderModule = device.createShaderModule({ code: `${sharedShaderCode}\n${agentShaderCode}\n${renderShaderCode}` });

  async function checkCompilation(module, label) {
    if (typeof module.getCompilationInfo !== 'function') return;
    const info = await module.getCompilationInfo();
    const errs = info.messages.filter((m) => m.type === 'error');
    const warns = info.messages.filter((m) => m.type !== 'error');
    if (errs.length || warns.length) {
      const formatMsg = (m) => `${m.type.toUpperCase()} ${m.lineNum}:${m.linePos} ${m.message}`;
      setHud(
        `${label} WGSL compilation messages:\n` +
          [...errs, ...warns].slice(0, 16).map(formatMsg).join('\n')
      );
    }
    if (errs.length) {
      throw new Error(`${label} WGSL failed to compile. See messages in the HUD.`);
    }
  }

  await checkCompilation(computeModule, 'compute');
  await checkCompilation(physicsModule, 'physics');
  await checkCompilation(renderModule, 'render');

  // --- Agents buffer ---
  const agentCount = 1000;

  // Ping-pong buffers: both store array<Agent>.
  const agentsA = device.createBuffer({
    label: 'agentsA',
    size: agentCount * AGENT_SIZE_BYTES,
    usage: GPUBufferUsage.STORAGE,
  });
  const agentsB = device.createBuffer({
    label: 'agentsB',
    size: agentCount * AGENT_SIZE_BYTES,
    usage: GPUBufferUsage.STORAGE,
  });

  // Params buffer (read-only storage):
  // params[0] = seed (initial random seed)
  // params[1] = frame counter (updated each frame)
  // params[2..N] = additional random values (can be injected from JS)
  const PARAMS_SIZE = 64; // 64 floats = 256 bytes
  const paramsData = new Float32Array(PARAMS_SIZE);
  
  // Initialize with crypto-quality random seed if available
  const getRandomSeed = () => {
    if (typeof crypto !== 'undefined' && crypto.getRandomValues) {
      const arr = new Uint32Array(1);
      crypto.getRandomValues(arr);
      return arr[0];
    }
    return Math.floor(Math.random() * 0xFFFFFFFF);
  };
  
  paramsData[0] = getRandomSeed(); // Initial seed
  paramsData[1] = 0; // Frame counter
  
  // Fill remaining with random values for future use
  for (let i = 2; i < PARAMS_SIZE; i++) {
    paramsData[i] = Math.random();
  }
  
  const paramsBuffer = device.createBuffer({
    label: 'params',
    size: paramsData.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(paramsBuffer, 0, paramsData);
  
  // Helper to inject fresh random values (call this when you need new entropy)
  const injectRandomValues = () => {
    paramsData[0] = getRandomSeed();
    for (let i = 2; i < PARAMS_SIZE; i++) {
      paramsData[i] = Math.random();
    }
    device.queue.writeBuffer(paramsBuffer, 0, paramsData);
  };

  // Render params buffer (read-only storage):
  // renderParams[0] = zoom
  // renderParams[1] = centerX
  // renderParams[2] = centerY
  // renderParams[3] = timeSeconds
  const renderParamsData = new Float32Array(4);
  const renderParamsBuffer = device.createBuffer({
    label: 'renderParams',
    size: renderParamsData.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });

  const uploadRenderParams = () => {
    renderParamsData[0] = camera.zoom;
    renderParamsData[1] = camera.centerX;
    renderParamsData[2] = camera.centerY;
    device.queue.writeBuffer(renderParamsBuffer, 0, renderParamsData);
  };
  uploadRenderParams();

  // Compute bind group (src RO, dst RW, params RO)
  const computeBindGroupLayout = device.createBindGroupLayout({
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.COMPUTE,
        buffer: { type: 'read-only-storage' },
      },
      {
        binding: 1,
        visibility: GPUShaderStage.COMPUTE,
        buffer: { type: 'storage' },
      },
      {
        binding: 2,
        visibility: GPUShaderStage.COMPUTE,
        buffer: { type: 'read-only-storage' },
      },
    ],
  });

  const computeBindGroupAB = device.createBindGroup({
    layout: computeBindGroupLayout,
    entries: [
      { binding: 0, resource: { buffer: agentsA } },
      { binding: 1, resource: { buffer: agentsB } },
      { binding: 2, resource: { buffer: paramsBuffer } },
    ],
  });

  const computeBindGroupBA = device.createBindGroup({
    layout: computeBindGroupLayout,
    entries: [
      { binding: 0, resource: { buffer: agentsB } },
      { binding: 1, resource: { buffer: agentsA } },
      { binding: 2, resource: { buffer: paramsBuffer } },
    ],
  });

  // Render bind group (RO storage in vertex)
  const renderBindGroupLayout = device.createBindGroupLayout({
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: { type: 'read-only-storage' },
      },
      {
        binding: 1,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: { type: 'read-only-storage' },
      },
    ],
  });

  const computePipelineLayout = device.createPipelineLayout({
    bindGroupLayouts: [computeBindGroupLayout],
  });

  const renderPipelineLayout = device.createPipelineLayout({
    bindGroupLayouts: [renderBindGroupLayout],
  });

  const renderBindGroupA = device.createBindGroup({
    layout: renderBindGroupLayout,
    entries: [
      { binding: 0, resource: { buffer: agentsA } },
      { binding: 1, resource: { buffer: renderParamsBuffer } },
    ],
  });

  const renderBindGroupB = device.createBindGroup({
    layout: renderBindGroupLayout,
    entries: [
      { binding: 0, resource: { buffer: agentsB } },
      { binding: 1, resource: { buffer: renderParamsBuffer } },
    ],
  });

  // Input: zoom with mouse wheel, pan with LMB drag.
  canvas.addEventListener(
    'wheel',
    (ev) => {
      ev.preventDefault();
      const { x: mx, y: my } = canvasRectToPixel(ev);
      const halfX = canvas.width * 0.5;
      const halfY = canvas.height * 0.5;

      const worldUnderCursorX = camera.centerX + (mx - halfX) / camera.zoom;
      const worldUnderCursorY = camera.centerY + (my - halfY) / camera.zoom;

      const factor = Math.exp(-ev.deltaY * 0.001);
      const newZoom = Math.min(20.0, Math.max(0.1, camera.zoom * factor));

      camera.zoom = newZoom;
      camera.centerX = worldUnderCursorX - (mx - halfX) / camera.zoom;
      camera.centerY = worldUnderCursorY - (my - halfY) / camera.zoom;

      uploadRenderParams();
    },
    { passive: false }
  );

  let dragging = false;
  let dragStart = { x: 0, y: 0, cx: 0, cy: 0, pid: 0 };
  canvas.addEventListener('pointerdown', (ev) => {
    if (ev.button !== 0) return;
    dragging = true;
    dragStart.pid = ev.pointerId;
    const { x, y } = canvasRectToPixel(ev);
    dragStart.x = x;
    dragStart.y = y;
    dragStart.cx = camera.centerX;
    dragStart.cy = camera.centerY;
    canvas.setPointerCapture(ev.pointerId);
  });
  canvas.addEventListener('pointermove', (ev) => {
    if (!dragging || ev.pointerId !== dragStart.pid) return;
    const { x, y } = canvasRectToPixel(ev);
    const dx = x - dragStart.x;
    const dy = y - dragStart.y;

    // Drag moves the content with the cursor (camera center shifts opposite of screen delta).
    camera.centerX = dragStart.cx - dx / camera.zoom;
    camera.centerY = dragStart.cy - dy / camera.zoom;
    uploadRenderParams();
  });
  const endDrag = (ev) => {
    if (ev.pointerId !== dragStart.pid) return;
    dragging = false;
  };
  canvas.addEventListener('pointerup', endDrag);
  canvas.addEventListener('pointercancel', endDrag);

  // --- Pipelines (created under error scopes so issues show in the HUD) ---
  let computeInitPipeline;
  {
    const { result, thrown, messages } = await withErrorScope(device, 'createComputePipeline(cs_init)', () =>
      device.createComputePipeline({
        layout: computePipelineLayout,
        compute: { module: computeModule, entryPoint: 'cs_init' },
      })
    );
    if (messages.length) setHud(messages.join('\n'));
    if (thrown) throw thrown;
    computeInitPipeline = result;
  }

  let physicsPipeline;
  {
    const { result, thrown, messages } = await withErrorScope(device, 'createComputePipeline(cs_physics)', () =>
      device.createComputePipeline({
        layout: computePipelineLayout,
        compute: { module: physicsModule, entryPoint: 'cs_physics' },
      })
    );
    if (messages.length) setHud(messages.join('\n'));
    if (thrown) throw thrown;
    physicsPipeline = result;
  }

  let renderPipeline;
  {
    const { result, thrown, messages } = await withErrorScope(device, 'createRenderPipeline', () =>
      device.createRenderPipeline({
        layout: renderPipelineLayout,
        vertex: { module: renderModule, entryPoint: 'vs_render' },
        fragment: {
          module: renderModule,
          entryPoint: 'fs_render',
          targets: [
            {
              format,
              blend: {
                color: {
                  operation: 'add',
                  srcFactor: 'src-alpha',
                  dstFactor: 'one-minus-src-alpha',
                },
                alpha: {
                  operation: 'add',
                  srcFactor: 'one',
                  dstFactor: 'one-minus-src-alpha',
                },
              },
            },
          ],
        },
        primitive: { topology: 'triangle-list' },
      })
    );
    if (messages.length) setHud(messages.join('\n'));
    if (thrown) throw thrown;
    renderPipeline = result;
  }

  // Run initialization once on the GPU (write into agentsB from agentsA, then we render agentsB first).
  // We pick AB so src!=dst to satisfy WebGPU's storage binding rules.
  {
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(computeInitPipeline);
    pass.setBindGroup(0, computeBindGroupAB);
    const workgroupSize = 256;
    const workgroupCount = Math.ceil(agentCount / workgroupSize);
    pass.dispatchWorkgroups(workgroupCount);
    pass.end();
    device.queue.submit([encoder.finish()]);
  }

  // Current ping-pong state: src is agentsB right after init.
  let ping = 0; // 0 => src=B,dst=A ; 1 => src=A,dst=B

  // Fixed-step simulation (frame-rate independent)
  const FIXED_DT = 1.0 / 60.0;
  const MAX_STEPS_PER_FRAME = 8;
  let simTime = 0.0;
  let accumulator = 0.0;

  let simStepIndex = 0;
  let renderFrameIndex = 0;
  let lastTime = performance.now();
  let lastNow = performance.now();
  let physicsEpochCount = 0;
  let renderFrameCount = 0;
  let physicsEPS = 0;  // Epochs per second
  let renderFPS = 0;   // Frames per second

  function frame(now) {
    try {
      // Accumulate real elapsed time
      const dtReal = Math.min(0.25, (now - lastNow) / 1000.0);
      lastNow = now;
      accumulator += dtReal;
      
      // Calculate rates every 30 physics epochs
      if (physicsEpochCount > 0 && (simStepIndex % 30 === 0)) {
        const delta = now - lastTime;
        physicsEPS = Math.round((physicsEpochCount * 1000) / delta);
        renderFPS = Math.round((renderFrameCount * 1000) / delta);
        physicsEpochCount = 0;
        renderFrameCount = 0;
        lastTime = now;
        setHud(`WebGPU running | Physics: ${physicsEPS} EPS | Render: ${renderFPS} FPS\nsim steps: ${simStepIndex} | render frames: ${renderFrameIndex}\nagents: ${agentCount}\nseed: ${paramsData[0].toFixed(0)}`);
      }
      
      const encoder = device.createCommandEncoder();

      // Step physics at fixed dt, possibly multiple times per render frame.
      let stepsThisFrame = 0;
      while (accumulator >= FIXED_DT && stepsThisFrame < MAX_STEPS_PER_FRAME) {
        simStepIndex++;
        physicsEpochCount++;

        // Update frame counter in params buffer (optional)
        if (simStepIndex % 10 === 0) {
          paramsData[1] = simStepIndex;
          device.queue.writeBuffer(paramsBuffer, 4, new Float32Array([simStepIndex]));
        }

        {
          const pass = encoder.beginComputePass();
          pass.setPipeline(physicsPipeline);
          pass.setBindGroup(0, ping === 0 ? computeBindGroupBA : computeBindGroupAB);
          const workgroupSize = 256;
          const workgroupCount = Math.ceil(agentCount / workgroupSize);
          pass.dispatchWorkgroups(workgroupCount);
          pass.end();
        }

        // Swap ping-pong buffers after each physics step.
        ping ^= 1;

        accumulator -= FIXED_DT;
        simTime += FIXED_DT;
        stepsThisFrame++;
      }

      // Render once per browser frame.
      renderFrameIndex++;
      renderFrameCount++;

      // Update time for render effects (e.g., propeller wiggle) from sim time
      renderParamsData[3] = simTime;
      device.queue.writeBuffer(renderParamsBuffer, 12, new Float32Array([renderParamsData[3]]));

      const colorAttachment = {
        view: context.getCurrentTexture().createView(),
        clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 1.0 },
        loadOp: 'clear',
        storeOp: 'store',
      };

      const pass = encoder.beginRenderPass({
        colorAttachments: [colorAttachment],
      });
      pass.setPipeline(renderPipeline);
      pass.setBindGroup(0, ping === 0 ? renderBindGroupA : renderBindGroupB);
      // 6 vertices per agent (two triangles)
      pass.draw(6, agentCount, 0, 0);
      pass.end();

      device.queue.submit([encoder.finish()]);

      // If we fell behind, drop accumulated time to avoid spiral.
      if (stepsThisFrame == MAX_STEPS_PER_FRAME) {
        accumulator = 0.0;
      }

      requestAnimationFrame(frame);
    } catch (err) {
      // Fail loudly on-screen.
      setHud(`Frame crashed:\n${String(err?.stack || err)}`);
      throw err;
    }
  }

  // Start the loop
  requestAnimationFrame(frame);
  
  // Expose utility functions for debugging/testing
  window.webgpuDebug = {
    injectRandomValues,
    paramsData,
    camera,
    simStepIndex: () => simStepIndex,
  };
}

init().catch((err) => {
  console.error(err);
  const msg = document.createElement('pre');
  msg.style.color = '#ffb4a2';
  msg.style.padding = '12px';
  msg.textContent = String(err?.stack || err);
  document.body.appendChild(msg);
});
