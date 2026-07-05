import React, { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import toast from 'react-hot-toast'
import { Palette, ChevronRight, AlertTriangle } from 'lucide-react'

import { useAppContext } from '../context/AppContext'
import ImageUpload from '../components/upload/ImageUpload'
import FaceSelector from '../components/upload/FaceSelector'
import { HairColorCard } from '../components/recommendations/RecommendationCard'
import LoadingSpinner, { StepLoader } from '../components/common/LoadingSpinner'

import { detectFacesHairColor, analyseHairColor } from '../services/api'

const ANALYSIS_STEPS = [
  'Detecting faces',
  'Verifying gender',
  'Analysing skin tone (CIELAB)',
  'Generating colour recommendations',
]

const SKIN_TONE_COLORS = {
  Fair:   '#FDDCB5',
  Light:  '#EAB88D',
  Medium: '#C68642',
  Olive:  '#8D5524',
  Brown:  '#5C3317',
  Dark:   '#2D1A0E',
}

export default function HairColorPage() {
  const { hairColorState: st, setHairColorState: setSt, resetHairColor } = useAppContext()
  const [loading, setLoading] = useState(false)
  const [analysisStep, setAnalysisStep] = useState(-1)
  const [error, setError] = useState(null)

  // ── Image selected ──────────────────────────────────────────────────────
  const handleImageSelected = async (file) => {
    setError(null)
    setSt(s => ({ ...s, uploadedImage: file, step: 'detecting' }))
    setLoading(true)
    try {
      const data = await detectFacesHairColor(file)
      if (data.face_count === 0) {
        setError('No face detected. Please upload a clear, well-lit photo.')
        setSt(s => ({ ...s, uploadedImage: null, step: 'upload' }))
        return
      }
      setSt(s => ({
        ...s,
        detectedFaces: data.faces,
        fullImageB64: data.full_image_b64,
        selectedFaceIndex: 0,
        step: 'faces',
      }))
    } catch {
      setError('Could not reach the server. Make sure the Flask backend is running on port 5001.')
      setSt(s => ({ ...s, uploadedImage: null, step: 'upload' }))
    } finally {
      setLoading(false)
    }
  }

  // ── Analyse ─────────────────────────────────────────────────────────────
  const handleAnalyse = async () => {
    setError(null)
    setLoading(true)
    setAnalysisStep(0)
    try {
      await new Promise(r => setTimeout(() => { setAnalysisStep(1); r() }, 600))
      await new Promise(r => setTimeout(() => { setAnalysisStep(2); r() }, 900))
      const data = await analyseHairColor(st.uploadedImage, st.selectedFaceIndex)
      setAnalysisStep(3)
      if (data.gender === 'Male') {
        setError('A male face was detected. SAAn AI is designed for female users only.')
        setSt(s => ({ ...s, step: 'faces' }))
        return
      }
      await new Promise(r => setTimeout(r, 400))
      setSt(s => ({ ...s, analysisResult: data, step: 'recommend' }))
      toast.success(`Skin tone: ${data.skin_tone} with ${data.undertone} undertone`)
    } catch (e) {
      setError(e?.response?.data?.error || 'Analysis failed. Please try again.')
    } finally {
      setLoading(false)
      setAnalysisStep(-1)
    }
  }

  const handleReset = () => { resetHairColor(); setError(null); setAnalysisStep(-1) }

  return (
    <div className="max-w-3xl mx-auto px-4 py-10 space-y-8">
      {/* Header */}
      <div className="text-center">
        <div className="inline-flex items-center gap-2 bg-amber-500/20 border border-amber-500/30 px-4 py-2 rounded-full text-amber-300 text-sm mb-4">
          <Palette size={14} />
          Hair Colour Recommendation
        </div>
        <h1 className="font-display text-4xl font-bold text-white mb-3">
          Find Your Perfect Hair Colour
        </h1>
        <p className="text-gray-400">
          Upload a photo — your skin tone is analysed automatically and you get personalised hair colour recommendations.
        </p>
      </div>

      {/* Progress */}
      <div className="flex items-center justify-center gap-1 text-xs text-gray-500 flex-wrap">
        {['Upload', 'Detect', 'Recommend'].map((s, i) => (
          <React.Fragment key={s}>
            <span className={`px-2 py-0.5 rounded-full ${
              ['upload','faces','recommend'][i] === st.step
                ? 'bg-amber-500/30 text-amber-300 font-medium' : 'text-gray-600'
            }`}>{s}</span>
            {i < 2 && <ChevronRight size={12} />}
          </React.Fragment>
        ))}
      </div>

      {/* Error */}
      <AnimatePresence>
        {error && (
          <motion.div initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
            className="flex items-start gap-3 bg-rose/10 border border-rose/30 rounded-xl px-4 py-3 text-rose text-sm">
            <AlertTriangle size={16} className="mt-0.5 flex-shrink-0" />
            {error}
          </motion.div>
        )}
      </AnimatePresence>

      {/* Loading */}
      {loading && (
        analysisStep >= 0
          ? <StepLoader steps={ANALYSIS_STEPS} currentStep={analysisStep} />
          : <LoadingSpinner message="Detecting faces…" />
      )}

      {/* Step: Upload */}
      {!loading && st.step === 'upload' && (
        <ImageUpload onImageSelected={handleImageSelected} preview={null} onClear={handleReset} />
      )}

      {/* Step: Face selection */}
      {!loading && (st.step === 'faces' || st.step === 'detecting') && st.fullImageB64 && (
        <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="space-y-5">
          <div className="rounded-2xl overflow-hidden border border-white/10">
            <img src={`data:image/jpeg;base64,${st.fullImageB64}`} alt="Uploaded"
              className="w-full max-h-96 object-contain bg-gray-900" />
          </div>
          <FaceSelector faces={st.detectedFaces} selectedIndex={st.selectedFaceIndex}
            onSelect={i => setSt(s => ({ ...s, selectedFaceIndex: i }))} />
          <button onClick={handleAnalyse} className="btn-primary w-full py-4 text-lg"
            style={{ background: 'linear-gradient(135deg,#f59e0b,#e11d48)' }}>
            <Palette size={18} /> Analyse Skin Tone <ChevronRight size={16} />
          </button>
        </motion.div>
      )}

      {/* Step: Recommendations */}
      {!loading && st.step === 'recommend' && st.analysisResult && (
        <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="space-y-6">
          {/* Skin tone summary */}
          <div className="card p-5 space-y-3">
            <div className="flex items-center gap-4 flex-wrap">
              <div className="w-14 h-14 rounded-2xl border-2 border-white/20 shadow-lg flex-shrink-0"
                style={{ backgroundColor: SKIN_TONE_COLORS[st.analysisResult.skin_tone] || '#888' }} />
              <div>
                <p className="text-gray-400 text-sm">Skin Tone</p>
                <p className="text-white font-bold text-2xl font-display">{st.analysisResult.skin_tone}</p>
                <p className="text-amber-300 text-sm capitalize">{st.analysisResult.undertone} undertone</p>
              </div>
            </div>
            {st.analysisResult.summary && (
              <p className="text-gray-300 text-sm italic border-t border-white/10 pt-3">
                "{st.analysisResult.summary}"
              </p>
            )}
          </div>

          <h2 className="text-white font-semibold text-lg">
            Recommended Colours for <span className="text-amber-300">{st.analysisResult.skin_tone}</span> Skin
          </h2>

          <div className="space-y-4">
            {st.analysisResult.recommendations.map((rec, i) => (
              <HairColorCard key={rec.name} rec={rec} index={i}
                selected={st.selectedColor?.name === rec.name}
                onSelect={r => setSt(s => ({ ...s, selectedColor: r }))} />
            ))}
          </div>

          <button onClick={handleReset} className="btn-secondary w-full">
            ↩ Start Over
          </button>
        </motion.div>
      )}
    </div>
  )
}
