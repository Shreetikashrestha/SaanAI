import React from 'react'
import { Link } from 'react-router-dom'
import { motion } from 'framer-motion'
import { Scissors, Palette, Brain, Shield, Zap, Star, ArrowRight, Sparkles } from 'lucide-react'

const features = [
  {
    icon: Brain,
    title: 'Face Shape Detection',
    description: 'Vision Transformer (ViT) model fine-tuned to classify your face shape — Oval, Round, Square, Heart, or Oblong.',
    color: 'from-purple-500 to-indigo-500',
  },
  {
    icon: Palette,
    title: 'Skin Tone Analysis',
    description: 'CIELAB colour space analysis detects your true skin tone and undertone (warm/cool/neutral) from your photo.',
    color: 'from-amber-500 to-orange-500',
  },
  {
    icon: Sparkles,
    title: 'AI Recommendations',
    description: 'Flan-T5 language model generates personalised hairstyle and hair colour recommendations with styling tips.',
    color: 'from-pink-500 to-rose-500',
  },
  {
    icon: Zap,
    title: 'Instant Visualisation',
    description: 'See your new hair colour applied in seconds via CIELAB-based colour transfer on the exact hair region.',
    color: 'from-cyan-500 to-blue-500',
  },
  {
    icon: Shield,
    title: 'Female-Focused',
    description: 'Gender classification ensures personalised processing. Male faces are politely declined for accurate results.',
    color: 'from-green-500 to-emerald-500',
  },
  {
    icon: Star,
    title: 'Group Photo Support',
    description: 'Upload a group photo and select which face to analyse — SAAn AI handles multi-face detection seamlessly.',
    color: 'from-violet-500 to-purple-500',
  },
]

const modules = [
  {
    path: '/hairstyle',
    title: 'Hairstyle Recommendation',
    description: 'Upload your photo → detect face shape → get 3 personalised hairstyle recommendations → visualise with AI',
    icon: Scissors,
    gradient: 'from-purple-600 to-indigo-700',
    badge: 'Powered by ViT + Gemini',
  },
  {
    path: '/haircolor',
    title: 'Hair Colour Recommendation',
    description: 'Upload your photo → analyse skin tone → get 3 matched hair colour recommendations → try them on instantly',
    icon: Palette,
    gradient: 'from-amber-500 to-rose-600',
    badge: 'Powered by CIELAB + Flan-T5',
  },
]

export default function Home() {
  return (
    <div className="overflow-hidden">
      {/* Hero */}
      <section className="relative min-h-[90vh] flex items-center justify-center px-4">
        <div className="absolute inset-0 bg-gradient-to-br from-primary/20 via-transparent to-rose/10 pointer-events-none" />
        <div className="absolute top-1/4 left-1/4 w-96 h-96 bg-primary/10 rounded-full blur-3xl pointer-events-none" />
        <div className="absolute bottom-1/4 right-1/4 w-64 h-64 bg-rose/10 rounded-full blur-3xl pointer-events-none" />

        <motion.div
          initial={{ opacity: 0, y: 30 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.7 }}
          className="relative z-10 text-center max-w-4xl mx-auto"
        >
          <div className="inline-flex items-center gap-2 bg-primary/20 border border-primary/30 px-4 py-2 rounded-full text-primary-light text-sm font-medium mb-6">
            <Sparkles size={14} />
            AI-Powered Hair Transformation
          </div>

          <h1 className="font-display text-5xl md:text-7xl font-bold text-white leading-tight mb-6">
            Discover Your
            <br />
            <span className="gradient-text">Perfect Style</span>
          </h1>

          <p className="text-gray-300 text-xl md:text-2xl max-w-2xl mx-auto leading-relaxed mb-10">
            SAAn AI analyses your face shape and skin tone to recommend hairstyles and hair colours tailored exclusively for you.
          </p>

          <div className="flex flex-col sm:flex-row gap-4 justify-center">
            <Link to="/hairstyle" className="btn-primary text-lg px-8 py-4">
              <Scissors size={20} />
              Try Hairstyle
              <ArrowRight size={16} />
            </Link>
            <Link to="/haircolor" className="btn-secondary text-lg px-8 py-4">
              <Palette size={20} />
              Try Hair Colour
            </Link>
          </div>

          <p className="mt-6 text-gray-500 text-sm">
            Female users only · No account required · Your images are processed locally
          </p>
        </motion.div>
      </section>

      {/* Modules */}
      <section className="px-4 py-20 max-w-7xl mx-auto">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="text-center mb-12"
        >
          <h2 className="section-title mb-4">Choose Your Module</h2>
          <p className="text-gray-400 text-lg">Two AI-powered experiences. One goal: your best look.</p>
        </motion.div>

        <div className="grid md:grid-cols-2 gap-6">
          {modules.map((mod, i) => (
            <motion.div
              key={mod.path}
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true }}
              transition={{ delay: i * 0.15 }}
            >
              <Link to={mod.path} className="block group">
                <div className={`relative rounded-3xl p-8 bg-gradient-to-br ${mod.gradient} overflow-hidden h-full`}>
                  <div className="absolute inset-0 bg-black/30" />
                  <div className="relative z-10">
                    <div className="w-14 h-14 bg-white/20 rounded-2xl flex items-center justify-center mb-5">
                      <mod.icon size={28} className="text-white" />
                    </div>
                    <span className="text-xs font-medium bg-white/20 px-3 py-1 rounded-full text-white/80">
                      {mod.badge}
                    </span>
                    <h3 className="font-display text-2xl font-bold text-white mt-3 mb-3">{mod.title}</h3>
                    <p className="text-white/70 text-sm leading-relaxed mb-6">{mod.description}</p>
                    <div className="flex items-center gap-2 text-white font-medium group-hover:gap-3 transition-all">
                      Try Now
                      <ArrowRight size={16} />
                    </div>
                  </div>
                </div>
              </Link>
            </motion.div>
          ))}
        </div>
      </section>

      {/* Features */}
      <section className="px-4 py-20 bg-white/2 border-y border-white/5">
        <div className="max-w-7xl mx-auto">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            className="text-center mb-12"
          >
            <h2 className="section-title mb-4">Powered by Real AI</h2>
            <p className="text-gray-400 text-lg max-w-2xl mx-auto">
              Each feature is built on production-grade machine learning models, not filters or guesswork.
            </p>
          </motion.div>

          <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-5">
            {features.map((feat, i) => (
              <motion.div
                key={i}
                initial={{ opacity: 0, y: 20 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true }}
                transition={{ delay: i * 0.08 }}
                className="card p-6 hover:border-white/20 transition-all"
              >
                <div className={`w-12 h-12 rounded-xl bg-gradient-to-br ${feat.color} flex items-center justify-center mb-4`}>
                  <feat.icon size={22} className="text-white" />
                </div>
                <h3 className="font-semibold text-white text-lg mb-2">{feat.title}</h3>
                <p className="text-gray-400 text-sm leading-relaxed">{feat.description}</p>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      {/* Tech stack */}
      <section className="px-4 py-16 max-w-4xl mx-auto text-center">
        <h2 className="section-title mb-8">Technology Stack</h2>
        <div className="flex flex-wrap justify-center gap-3">
          {[
            'React + Vite', 'TailwindCSS', 'Framer Motion',
            'Flask', 'PyTorch', 'Vision Transformer (ViT)',
            'Flan-T5', 'SegFormer', 'MediaPipe',
            'DeepFace', 'OpenCV', 'CIELAB', 'Gemini AI',
          ].map(tech => (
            <span key={tech} className="px-4 py-2 bg-white/5 border border-white/10 rounded-full text-sm text-gray-300">
              {tech}
            </span>
          ))}
        </div>
      </section>
    </div>
  )
}
