export interface StatCardProps {
  title: string
  value: number | string
  icon: React.ElementType
  color?: string
  subtitle?: string
}

export function StatCard({
  title,
  value,
  icon: Icon,
  color = 'bg-blue-50 text-blue-600 border-blue-100',
  subtitle,
}: StatCardProps) {
  return (
    <div className={`rounded-xl border p-5 ${color}`}>
      <div className="flex items-center justify-between">
        <div>
          <p className="text-sm font-medium text-gray-600">{title}</p>
          <p className="text-2xl font-bold">{value}</p>
          {subtitle && <p className="text-xs text-gray-500 mt-1">{subtitle}</p>}
        </div>
        <div className="w-10 h-10 rounded-lg flex items-center justify-center bg-white/50">
          <Icon className="w-5 h-5" />
        </div>
      </div>
    </div>
  )
}
