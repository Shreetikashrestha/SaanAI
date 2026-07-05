import React from 'react'
import { motion } from 'framer-motion'

export default function LoadingSpinner({ message = 'Analysing…', subtext = '' }) {
  return (
    <div className="flex flex-col items-center justify-center gap-4 py-12">
      <div className="relative">
        <div className="w-16 h-16 rounded-full border-4 border-white/10 border-t-primary animate-spin" />
        <div className="absolute inset-0 w-16 h-16 rounded-full border-4 border-transparent border-b-accent/40 animate-spin" style={{ animationDuration: '1.5s' }} />
      </div>
      <div className="text-center">
        <p className="text-white font-medium text-lg">{message}</p>
        {subtext && <p className="text-gray-400 text-sm mt-1">{subtext}</p>}
      </div>
    </div>
  )
}

export function StepLoader({ steps, currentStep }) {
  return (
    <div className="space-y-3 py-6">
      {steps.map((step, i) => (
        <motion.div
          key={i}
          initial={{ opacity: 0, x: -10 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ delay: i * 0.15 }}
          className="flex items-center gap-3"
        >
          <div className={`w-7 h-7 rounded-full flex items-center justify-center text-xs font-bold flex-shrink-0 ${
            i < currentStep
              ? 'bg-primary text-white'
              : i === currentStep
              ? 'bg-primary/30 text-primary-light ring-2 ring-primary animate-pulse'
              : 'bg-white/10 text-gray-500'
          }`}>
            {i < currentStep ? '✓' : i + 1}
          </div>
          <span className={`text-sm ${i <= currentStep ? 'text-white' : 'text-gray-500'}`}>
            {step}
          </span>
        </motion.div>
      ))}
    </div>
  )
}
