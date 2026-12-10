const path = require('node:path')
const { app, BrowserWindow, Menu } = require('electron')

const url = new URL(process.env.NEXUSMIND_DESKTOP_URL || 'http://127.0.0.1:5173/')
if (url.protocol !== 'http:' || !['127.0.0.1', '[::1]', 'localhost'].includes(url.hostname)
    || url.username || url.password) {
  throw new Error('ChatBI Desktop must use the local workspace URL.')
}

const eventChannel = 'chatbi:desktop-event'
let window
let eventSequence = 0
let activeView = 'chat'

function dispatch(type, fields = {}) {
  if (window && !window.isDestroyed() && window.webContents.getURL()) {
    window.webContents.send(eventChannel, { version: 1, id: ++eventSequence, type, ...fields })
  }
}

function show(view) {
  activeView = view
  dispatch('view', { view })
}

function createWindow() {
  window = new BrowserWindow({
    title: 'ChatBI Desktop',
    width: 1440,
    height: 940,
    minWidth: 760,
    minHeight: 560,
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      sandbox: true,
      contextIsolation: true,
      nodeIntegration: false,
    },
  })
  const contents = window.webContents
  contents.session.setPermissionCheckHandler(() => false)
  contents.session.setPermissionRequestHandler((_contents, _permission, reply) => reply(false))
  contents.setWindowOpenHandler(() => ({ action: 'deny' }))
  const restrict = (event, target) => {
    if (new URL(target).origin !== url.origin) event.preventDefault()
  }
  contents.on('will-navigate', restrict)
  contents.on('will-redirect', restrict)
  contents.on('did-finish-load', () => show(activeView))
  window.on('focus', () => dispatch('focus', { focused: true }))
  window.on('blur', () => dispatch('focus', { focused: false }))
  window.on('closed', () => { window = null })
  window.loadURL(url.href)
}

app.whenReady().then(() => {
  Menu.setApplicationMenu(Menu.buildFromTemplate([
    { label: '工作台', submenu: [
      { id: 'show-chat', label: '问数', accelerator: 'CmdOrCtrl+1', click: () => show('chat') },
      { id: 'show-session-replay', label: '会话回放', accelerator: 'CmdOrCtrl+2', click: () => show('sessions') },
      { type: 'separator' }, { role: 'reload' }, { role: 'quit' },
    ] },
  ]))
  createWindow()
  app.on('activate', () => {
    if (!BrowserWindow.getAllWindows().length) createWindow()
  })
})

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit()
})
