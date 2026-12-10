const { contextBridge, ipcRenderer } = require('electron')

const listeners = new Set()
let currentView
ipcRenderer.on('chatbi:desktop-event', (_event, payload) => {
  if (payload?.version !== 1 || !Number.isSafeInteger(payload.id)) return
  if (payload.type === 'view' && ['chat', 'sessions'].includes(payload.view)) {
    currentView = payload
  } else if (payload.type !== 'focus' || typeof payload.focused !== 'boolean') {
    return
  }
  for (const listener of listeners) listener(payload)
})

contextBridge.exposeInMainWorld('chatBIDesktop', {
  onEvent(callback) {
    listeners.add(callback)
    if (currentView) callback(currentView)
    return () => listeners.delete(callback)
  },
})
