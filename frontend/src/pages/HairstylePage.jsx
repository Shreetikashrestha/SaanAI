import React, { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import toast from 'react-hot-toast'
import { Scissors, ChevronRight, AlertTriangle } from 'lucide-react'

import { useAppContext } from '../context/AppContext'
import ImageUpload from '../components/upload/ImageUpload'
import FaceSelector from '../components/upload/FaceSelector'
import { HairstyleCard } from '../components/recommendations/RecommendationCard'
import LoadingSpinner, { StepLoader } from '../components/common/LoadingSpinner'

import { detectFacesHairstyle, analyseHairstyle } from '../services/api'

const ANALYSIS_STEPS = [
  'Detecting faces',
  'Verifying gender',
  'Classifying face shape',
  'Generating personalised recommendations',
]

export default function HairstylePage() {
  const { hairstyleState: st, setHairstyleState: setSt, resetHairstyle } = useAppContext()
  const [loading, setLoading] = useState(false)
  const [analysisStep, setAnalysisStep] = useState(-1)
  const [error, setError] = useState(null)

  // ── Image selected ──────────────────────────────────────────────────────
  const handleImageSelected = async (file) => {
    setError(null)
    setSt(s => ({ ...s, uploadedImage: file, step: 'detecting' }))
    setLoading(true)
    try {
      const data = await detectFacesHairstyle(file)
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
    const step = (n, ms) => new Promise(r => setTimeout(() => { setAnalysisStep(n); r() }, ms))
    try {
      await step(1, 400); await step(2, 400); await step(3, 400)
      const data = await analyseHairstyle(st.uploadedImage, st.selectedFaceIndex)
      if (data.gender === 'Male') {
        setError('A male face was detected. HairVista AI is designed for female users only.')
        setSt(s => ({ ...s, step: 'faces' }))
        return
      }
      setSt(s => ({ ...s, analysisResult: data, step: 'recommend' }))
      toast.success(`${data.face_shape} face shape detected!`)
    } catch (e) {
      setError(e?.response?.data?.error || 'Analysis failed. Please try again.')
    } finally {
      setLoading(false)
      setAnalysisStep(-1)
    }
  }

  const handleReset = () => { resetHairstyle(); setError(null); setAnalysisStep(-1) }

  return (
    <div className="max-w-3xl mx-auto px-4 py-10 space-y-8">
      {/* Header */}
      <div className="text-center">
        <div className="inline-flex items-center gap-2 bg-primary/20 border border-primary/30 px-4 py-2 rounded-full text-primary-light text-sm mb-4">
          <Scissors size={14} />
          Hairstyle Recommendation
        </div>
        <h1 className="font-display text-4xl font-bold text-white mb-3">
          Find Your Perfect Hairstyle
        </h1>
        <p className="text-gray-400">
          Upload a photo — your face shape is detected automatically and you get 3 personalised hairstyle recommendations.
        </p>
      </div>

      {/* Progress breadcrumb */}
      <div className="flex items-center justify-center gap-1 text-xs text-gray-500 flex-wrap">
        {['Upload', 'Detect', 'Recommend'].map((s, i) => (
          <React.Fragment key={s}>
            <span className={`px-2 py-0.5 rounded-full ${
              ['upload','faces','recommend'][i] === st.step
                ? 'bg-primary/30 text-primary-light font-medium' : 'text-gray-600'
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
          <button onClick={handleAnalyse} className="btn-primary w-full py-4 text-lg">
            <Scissors size={18} /> Analyse Face Shape <ChevronRight size={16} />
          </button>
        </motion.div>
      )}

      {/* Step: Recommendations */}
      {!loading && st.step === 'recommend' && st.analysisResult && (
        <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="space-y-6">
          {/* Face shape summary */}
          <div className="card p-5 space-y-3">
            <div className="flex items-center justify-between flex-wrap gap-3">
              <div>
                <p className="text-gray-400 text-sm">Detected Face Shape</p>
                <p className="text-white font-bold text-2xl font-display">{st.analysisResult.face_shape}</p>
                <span className="text-xs px-2 py-0.5 rounded-full mt-1 inline-block bg-emerald-500/20 text-emerald-300">
                  {st.analysisResult.classification_method === 'vit' ? 'ViT Model' : 'Geometric Analysis'}
                </span>
              </div>
              <div className="text-right">
                <p className="text-gray-400 text-sm">Confidence</p>
                <p className="text-primary-light font-bold text-xl">
                  {Math.round(st.analysisResult.face_shape_confidence * 100)}%
                </p>
              </div>
            </div>
            {st.analysisResult.summary && (
              <p className="text-gray-300 text-sm italic border-t border-white/10 pt-3">
                "{st.analysisResult.summary}"
              </p>
            )}
          </div>

          <h2 className="text-white font-semibold text-lg">
            Recommended Hairstyles for <span className="text-primary-light">{st.analysisResult.face_shape}</span> Face
          </h2>

          <div className="space-y-6">
            {st.analysisResult.recommendations.map((rec, i) => (
              <HairstyleCard key={rec.name} rec={rec} index={i} />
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
