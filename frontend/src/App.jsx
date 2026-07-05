import React from 'react'
import { BrowserRouter, Routes, Route } from 'react-router-dom'
import { Toaster } from 'react-hot-toast'
import { AppProvider } from './context/AppContext'
import Navbar from './components/common/Navbar'
import Home from './pages/Home'
import HairstylePage from './pages/HairstylePage'
import HairColorPage from './pages/HairColorPage'

export default function App() {
  return (
    <AppProvider>
      <BrowserRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
        <div className="min-h-screen flex flex-col">
          <Navbar />
          <main className="flex-1">
            <Routes>
              <Route path="/"          element={<Home />} />
              <Route path="/hairstyle" element={<HairstylePage />} />
              <Route path="/haircolor" element={<HairColorPage />} />
            </Routes>
          </main>
        </div>
        <Toaster
          position="top-right"
          toastOptions={{
            style: { background: '#1e1e2e', color: '#fff', border: '1px solid #ffffff20' },
            success: { iconTheme: { primary: '#7C3AED', secondary: '#fff' } },
            error:   { iconTheme: { primary: '#F43F5E', secondary: '#fff' } },
          }}
        />
      </BrowserRouter>
    </AppProvider>
  )
}
