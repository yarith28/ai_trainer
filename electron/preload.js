const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("trainer", {
  health: () => ipcRenderer.invoke("app:health"),
  startRun: (payload) => ipcRenderer.invoke("run:start", payload),
  stopRun: () => ipcRenderer.invoke("run:stop"),
  startTraining: (payload) => ipcRenderer.invoke("train:start", payload),
  stopTraining: () => ipcRenderer.invoke("train:stop"),
  listJobs: () => ipcRenderer.invoke("jobs:list"),
  createJob: (payload) => ipcRenderer.invoke("jobs:create", payload),
  getJob: (jobId) => ipcRenderer.invoke("jobs:get", jobId),
  saveJob: (payload) => ipcRenderer.invoke("jobs:save", payload),
  duplicateJob: (jobId) => ipcRenderer.invoke("jobs:duplicate", jobId),
  deleteJob: (jobId) => ipcRenderer.invoke("jobs:delete", jobId),
  runJob: (jobId) => ipcRenderer.invoke("jobs:run", jobId),
  stopJob: (jobId) => ipcRenderer.invoke("jobs:stop", jobId),
  startDataGeneration: (payload) => ipcRenderer.invoke("data:start", payload),
  stopDataGeneration: () => ipcRenderer.invoke("data:stop"),
  selectDirectory: (payload) => ipcRenderer.invoke("dialog:select-directory", payload),
  onState: (callback) => {
    ipcRenderer.on("run:state", (_event, data) => callback(data));
  },
  onStream: (callback) => {
    ipcRenderer.on("run:stream", (_event, data) => callback(data));
  },
  onDone: (callback) => {
    ipcRenderer.on("run:done", (_event, data) => callback(data));
  },
  onTrainState: (callback) => {
    ipcRenderer.on("train:state", (_event, data) => callback(data));
  },
  onTrainStream: (callback) => {
    ipcRenderer.on("train:stream", (_event, data) => callback(data));
  },
  onTrainDone: (callback) => {
    ipcRenderer.on("train:done", (_event, data) => callback(data));
  },
  onJobsChanged: (callback) => {
    ipcRenderer.on("jobs:changed", (_event, data) => callback(data));
  },
  onDataState: (callback) => {
    ipcRenderer.on("data:state", (_event, data) => callback(data));
  },
  onDataStream: (callback) => {
    ipcRenderer.on("data:stream", (_event, data) => callback(data));
  },
  onDataExample: (callback) => {
    ipcRenderer.on("data:example", (_event, data) => callback(data));
  },
  onDataDone: (callback) => {
    ipcRenderer.on("data:done", (_event, data) => callback(data));
  },
});
