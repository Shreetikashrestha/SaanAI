import React from 'react'
import { motion } from 'framer-motion'
import { CheckCircle, Users } from 'lucide-react'

export default function FaceSelector({ faces, selectedIndex, onSelect }) {
  if (!faces || faces.length === 0) return null

  if (faces.length === 1) {
    return (
      <div className="flex items-center gap-2 text-green-400 text-sm">
        <CheckCircle size={16} />
        <span>1 face detected — proceeding automatically</span>
      </div>
    )
  }

  return (
    <div className="space-y-3">
      <div className="flex items-center gap-2 text-gray-300 text-sm">
        <Users size={16} />
        <span>{faces.length} faces detected — select the person to analyse</span>
      </div>
      <div className="flex flex-wrap gap-3">
        {faces.map((face, i) => (
          <motion.button
            key={face.index}
            whileHover={{ scale: 1.05 }}
            whileTap={{ scale: 0.97 }}
            onClick={() => onSelect(i)}
            className={`relative rounded-xl overflow-hidden border-2 transition-all ${
              selectedIndex === i
                ? 'border-primary shadow-lg shadow-primary/40'
                : 'border-white/20 hover:border-white/40'
            }`}
          >
            <img
              src={`data:image/jpeg;base64,${face.thumbnail_b64}`}
              alt={`Face ${i + 1}`}
              className="w-20 h-20 object-cover"
            />
            {selectedIndex === i && (
              <div className="absolute inset-0 bg-primary/20 flex items-center justify-center">
                <CheckCircle size={24} className="text-white drop-shadow" />
              </div>
            )}
            <div className="absolute bottom-0 inset-x-0 text-xs text-center py-0.5 bg-black/50 text-gray-300">
              #{i + 1}
            </div>
          </motion.button>
        ))}
      </div>
    </div>
  )
}
