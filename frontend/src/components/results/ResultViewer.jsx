import React, { useState } from 'react'
import { motion } from 'framer-motion'
import { Download, RotateCcw, ArrowLeftRight, AlertTriangle } from 'lucide-react'

export default function ResultViewer({ originalB64, resultB64, label, onReset }) {
  const [showOriginal, setShowOriginal] = useState(false)

  const hasResult = !!resultB64
  const hasOriginal = !!originalB64

  const download = () => {
    if (!hasResult) return
    const link = document.createElement('a')
    link.href = `data:image/jpeg;base64,${resultB64}`
    link.download = `hairvista-${label.toLowerCase().replace(/\s/g, '-')}-result.jpg`
    link.click()
  }

  const displayB64 = showOriginal ? originalB64 : resultB64
  const displayValid = showOriginal ? hasOriginal : hasResult

  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.97 }}
      animate={{ opacity: 1, scale: 1 }}
      className="space-y-4"
    >
      {/* Main image display */}
      <div className="relative rounded-2xl overflow-hidden border border-white/10 bg-gray-900">
        {displayValid ? (
          <img
            src={`data:image/jpeg;base64,${displayB64}`}
            alt={showOriginal ? 'Original' : `Result with ${label}`}
            className="w-full max-h-[520px] object-contain"
          />
        ) : (
          <div className="flex flex-col items-center justify-center h-72 text-gray-500 gap-3">
            <AlertTriangle size={32} className="text-amber-400" />
            <p className="text-sm text-center px-6">
              {showOriginal
                ? 'Original image unavailable'
                : 'Preview generation failed — try re-analysing the photo'}
            </p>
          </div>
        )}
        <div className="absolute top-3 left-3 bg-gray-900/80 backdrop-blur px-3 py-1 rounded-full text-xs text-gray-300">
          {showOriginal ? 'Original' : `✨ ${label}`}
        </div>
      </div>

      {/* Before / After comparison strip */}
      <div className="grid grid-cols-2 gap-3">
        <div className="rounded-xl overflow-hidden border border-white/10">
          {hasOriginal ? (
            <img src={`data:image/jpeg;base64,${originalB64}`} alt="Before" className="w-full h-32 object-cover" />
          ) : (
            <div className="w-full h-32 bg-white/5 flex items-center justify-center text-gray-600 text-xs">No image</div>
          )}
          <p className="text-center text-xs text-gray-400 py-1.5 bg-white/5">Before</p>
        </div>
        <div className="rounded-xl overflow-hidden border border-primary/30">
          {hasResult ? (
            <img src={`data:image/jpeg;base64,${resultB64}`} alt="After" className="w-full h-32 object-cover" />
          ) : (
            <div className="w-full h-32 bg-primary/5 flex items-center justify-center text-gray-600 text-xs">Generation failed</div>
          )}
          <p className="text-center text-xs text-primary-light py-1.5 bg-primary/10">After</p>
        </div>
      </div>

      <div className="flex flex-wrap gap-3">
        <button
          onClick={() => setShowOriginal(v => !v)}
          className="btn-secondary flex-1 min-w-[140px]"
        >
          <ArrowLeftRight size={16} />
          {showOriginal ? 'Show Result' : 'Show Original'}
        </button>
        <button
          onClick={download}
          disabled={!hasResult}
          className="btn-primary flex-1 min-w-[140px]"
        >
          <Download size={16} />
          Download
        </button>
        <button onClick={onReset} className="btn-secondary w-full">
          <RotateCcw size={16} />
          Start Over
        </button>
      </div>
    </motion.div>
  )
}
