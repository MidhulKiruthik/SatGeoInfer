import { motion } from 'framer-motion';

interface CoverageMapProps {
  coverageMap: Record<string, number>;
}

const CoverageMap: React.FC<CoverageMapProps> = ({ coverageMap }) => {
  const entries = Object.entries(coverageMap)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 16);

  if (entries.length === 0) {
    return null;
  }

  const maxValue = entries[0][1] || 1;

  return (
    <section className="py-16 px-4 sm:px-6">
      <div className="max-w-5xl mx-auto">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="glass-card p-6 sm:p-8"
        >
          <h3 className="text-xl font-semibold text-white mb-2">Coverage Heatmap (Top Cells)</h3>
          <p className="text-sm text-gray-400 mb-6">Index density by 0.5 degree grid cell.</p>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            {entries.map(([cell, count]) => {
              const strength = Math.max(0.12, count / maxValue);
              return (
                <div
                  key={cell}
                  className="rounded-xl border border-white/10 p-3"
                  style={{ background: `linear-gradient(90deg, rgba(59,130,246,${strength}) 0%, rgba(34,197,94,${strength * 0.7}) 100%)` }}
                >
                  <div className="text-xs text-gray-200 truncate">{cell}</div>
                  <div className="text-lg font-bold text-white">{count}</div>
                </div>
              );
            })}
          </div>
        </motion.div>
      </div>
    </section>
  );
};

export default CoverageMap;
