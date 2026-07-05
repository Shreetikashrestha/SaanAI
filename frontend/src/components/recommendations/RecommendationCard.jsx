import React, { useState } from 'react'
import { motion } from 'framer-motion'
import { Sparkles, Scissors, ImageOff, CheckCircle } from 'lucide-react'

export function HairstyleCard({ rec, index }) {
  const [imgError, setImgError] = useState(false)
  const imgSrc = `/assets/hairstyles/${rec.image_file}`

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: index * 0.12 }}
      className="rounded-2xl overflow-hidden border border-white/10 bg-white/5"
    >
      {/* Hairstyle image */}
      <div className="relative w-full bg-gray-900 overflow-hidden">
        {!imgError ? (
          <img
            src={imgSrc}
            alt={rec.name}
            onError={() => setImgError(true)}
            className="w-full h-auto object-contain"
          />
        ) : (
          <div className="w-full h-48 flex flex-col items-center justify-center gap-2 text-gray-600">
            <ImageOff size={32} />
            <p className="text-xs">Image coming soon</p>
          </div>
        )}
        <div className="absolute top-3 left-3 bg-primary/90 backdrop-blur px-3 py-1 rounded-full text-xs text-white font-semibold">
          #{index + 1}
        </div>
      </div>

      {/* Content */}
      <div className="p-5 space-y-3">
        <div className="flex items-start gap-2">
          <Scissors size={18} className="text-primary-light flex-shrink-0 mt-0.5" />
          <h3 className="font-bold text-white text-xl leading-tight">{rec.name}</h3>
        </div>

        <p className="text-gray-300 text-sm leading-relaxed">{rec.description}</p>

        {rec.why_it_works && (
          <div className="bg-emerald-500/10 border border-emerald-500/20 rounded-xl px-4 py-3">
            <p className="text-xs font-semibold text-emerald-400 mb-1">Why it works for your face shape</p>
            <p className="text-emerald-100/80 text-sm leading-relaxed">{rec.why_it_works}</p>
          </div>
        )}

        {rec.llm_description && (
          <div className="flex items-start gap-2 bg-primary/10 rounded-xl p-3 border border-primary/20">
            <Sparkles size={14} className="text-primary-light flex-shrink-0 mt-0.5" />
            <p className="text-primary-light text-xs leading-relaxed">{rec.llm_description}</p>
          </div>
        )}

        {rec.styling_tip && (
          <div className="flex items-start gap-2 pt-1">
            <span className="text-xs font-semibold text-amber-400 flex-shrink-0 mt-0.5">💡 Styling tip:</span>
            <span className="text-gray-300 text-xs leading-relaxed">{rec.styling_tip}</span>
          </div>
        )}
      </div>
    </motion.div>
  )
}

export function HairColorCard({ rec, selected, onSelect, index }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: index * 0.1 }}
      onClick={() => onSelect(rec)}
      className={`cursor-pointer rounded-2xl p-5 border-2 transition-all duration-200 ${
        selected
          ? 'border-primary bg-primary/15 shadow-lg shadow-primary/20'
          : 'border-white/10 bg-white/5 hover:border-white/30 hover:bg-white/10'
      }`}
    >
      <div className="flex items-start gap-4">
        <div
          className="w-14 h-14 rounded-2xl flex-shrink-0 border-2 border-white/20 shadow-lg"
          style={{ backgroundColor: rec.hex || '#555' }}
        />
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 mb-1">
            {selected && <CheckCircle size={14} className="text-primary-light flex-shrink-0" />}
            <h3 className="font-semibold text-white">{rec.name}</h3>
          </div>
          <p className="text-gray-300 text-sm leading-relaxed mb-2">{rec.description}</p>
          {rec.llm_description && (
            <div className="flex items-start gap-2 bg-primary/10 rounded-xl p-2.5 border border-primary/20">
              <Sparkles size={13} className="text-primary-light flex-shrink-0 mt-0.5" />
              <p className="text-primary-light text-xs leading-relaxed">{rec.llm_description}</p>
            </div>
          )}
          {rec.care_tip && (
            <p className="mt-2 text-xs">
              <span className="font-semibold text-amber-400">Care tip:</span>{' '}
              <span className="text-gray-300">{rec.care_tip}</span>
            </p>
          )}
        </div>
      </div>
    </motion.div>
  )
}
